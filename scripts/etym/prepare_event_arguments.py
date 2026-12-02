"""Prepare UD argument labels and read one private native raster split at a time.

samples(split) yields (case_id, words, predicate, actor, undergoer, passive, inherited).
Each word is bytes of consecutive row-major 32 x 32 uint8 cells. Positions are
zero-based. A missing argument is len(words). The case ID ends in # and the
one-based CoNLL-U predicate ID. The reader needs only the selected ZIP file.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.etym.audit_discourse_coverage import line, packed, read, save, sha

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/optical_event_arguments"
DATA = WORK / "data"
PUBLIC = ROOT / "references/evidence/optical_event_arguments"
RAW = ROOT / "data/raw/ud_english_roles_215"
PINS = ROOT / "references/evidence/natural_pictured_roles_v1"
PROTOCOL = ROOT / "references/optical_event_arguments_protocol.md"
REGISTERED = "2e278a54291357952dfb065456fef719cfb59e3568cd40e8582101125283b40c"
SPLITS = {"train": ("EWT", "GUM"), "EWT": ("EWT",), "GUM": ("GUM",), "PUD": ("PUD",)}
LOCATORS = "source_locators.jsonl.gz"
CELL = 1024


def sources():
    if sha(PROTOCOL) != REGISTERED:
        raise ValueError("Changed coordination registration")
    usual, pud = read(PINS / "corpus.json"), read(PINS / "pud.json")
    manifest = {}
    for split, corpora in SPLITS.items():
        for corpus in corpora:
            part = "train" if split == "train" else "test" if corpus == "PUD" else "dev"
            name = f"{corpus}/en_{corpus.lower()}-ud-{part}.conllu"
            pin = pud["raw"] if corpus == "PUD" else usual["files"][name]
            if sha(RAW / name) != pin:
                raise ValueError(f"Changed pinned source {name}")
            rev = pud["revision"] if corpus == "PUD" else usual["revisions"][corpus]
            manifest[name] = dict(split=split, corpus=corpus, revision=rev, sha256=pin)
    return manifest


def arguments(fields):
    """Extract basic-dependency argument heads, returning cases and verb exclusions."""
    n = len(fields)
    if [int(f[0]) for f in fields] != list(range(1, n + 1)):
        raise ValueError("Noncontiguous syntactic word IDs")
    children = defaultdict(list)
    for i, f in enumerate(fields):
        children[int(f[6]) - 1].append(i)
    rel = [f[7].split(":") for f in fields]
    verbs = {i for i, f in enumerate(fields) if f[3] == "VERB"}
    # Only a basic verbal conjunct can acquire another verb's nominal subject.
    governor = {}
    direct_passive = {}
    for i in verbs:
        head = int(fields[i][6]) - 1
        if rel[i][0] == "conj" and head in verbs:
            governor[i] = head
        direct_passive[i] = "Voice=Pass" in fields[i][5].split("|") or any(
            rel[j][0] in ("aux", "nsubj", "csubj") and "pass" in rel[j][1:]
            for j in children[i]
        )

    def subject(i):
        visited = set()
        here = i
        while here not in visited:
            visited.add(here)
            deps = children[here]
            prefix = "direct_" if here == i else "inherited_"
            if any(rel[j][0] == "expl" for j in deps):
                return prefix + "expletive"
            subjects = [j for j in deps if rel[j][0] in ("nsubj", "csubj")]
            if len(subjects) > 1:
                return prefix + "multiple_subjects"
            if subjects:
                j = subjects[0]
                return (j if rel[j][0] == "nsubj" else n), here != i, here == i
            if here not in governor:
                return n, False, False
            here = governor[here]
        raise ValueError("Cyclic verbal coordination")

    cases, skipped = [], Counter()
    for i in sorted(verbs):
        found = subject(i)
        if isinstance(found, str):
            skipped[found] += 1
            continue
        sub, from_governor, own_subject = found
        deps = children[i]
        passive = direct_passive[i] or (
            not own_subject
            and fields[i][4] == "VBN"
            and i in governor
            and direct_passive[governor[i]]
            and not any(rel[j][0] == "aux" for j in deps)
        )
        if passive:
            fillers = [
                j
                for j in deps
                if fields[j][7] == "obl:agent"
                and any(
                    rel[k][0] == "case" and fields[k][1].casefold() == "by"
                    for k in children[j]
                )
            ]
        else:
            fillers = [j for j in deps if rel[j][0] == "obj"]
        if len(fillers) > 1:
            skipped["multiple_by_agents" if passive else "multiple_objects"] += 1
            continue
        partner = fillers[0] if fillers else n
        actor, undergoer = (partner, sub) if passive else (sub, partner)
        cases.append((i, actor, undergoer, passive, from_governor and sub != n))
    return cases, skipped


def samples(split):
    """Stream the requested split independently, without rendering or opening treebanks."""
    if split not in SPLITS:
        raise ValueError(f"Unknown event-argument split {split!r}")
    yield from archive_samples(DATA / f"{split}.zip")


def archive_samples(path):
    with ZipFile(path) as archive:
        raw = archive.read("glyphs.bin")
        cells = [raw[i : i + CELL] for i in range(0, len(raw), CELL)]
        with archive.open("words.jsonl") as stream:
            words = [b"".join(cells[g] for g in ids) for ids in map(json.loads, stream)]
        with archive.open("sentences.jsonl") as stream:
            for record in map(json.loads, stream):
                page = tuple(words[j] for j in record["words"])
                for pred, actor, undergoer, passive, inherited in record["predicates"]:
                    yield (
                        f"{record['source']}#{pred + 1}",
                        page,
                        pred,
                        actor,
                        undergoer,
                        passive,
                        inherited,
                    )


class WordTable:
    """Intern exact visible ink within this split, including across spelling aliases."""

    def __init__(self, render):
        self.render = render
        self.cells = {}
        self.words = {}
        self.forms = {}
        self.hashes = []

    def encode(self, form):
        if form not in self.forms:
            ink = self.render(form)
            if not ink:
                raise ValueError("Word has no visible glyph")
            if len(ink) % CELL:
                raise ValueError("Bad native cell size")
            ids = tuple(
                self.cells.setdefault(ink[i : i + CELL], len(self.cells))
                for i in range(0, len(ink), CELL)
            )
            if ids not in self.words:
                self.words[ids] = len(self.words)
                self.hashes.append(sha256(ink).digest())
            self.forms[form] = self.words[ids]
        return self.forms[form]

    def archive(self, path, rows):
        with ZipFile(path, "w") as z:
            for name, content in (
                ("glyphs.bin", b"".join(self.cells)),
                ("words.jsonl", b"".join(line(w) for w in self.words)),
                ("sentences.jsonl", b"".join(map(line, rows))),
            ):
                z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)


def role_counts(predicates, n):
    counts = Counter()
    for _, actor, undergoer, passive, inherited in predicates:
        counts["passive" if passive else "active"] += 1
        counts["inherited_subject"] += inherited
        counts["actor_missing" if actor == n else "actor_present"] += 1
        counts["undergoer_missing" if undergoer == n else "undergoer_present"] += 1
        counts["both_missing"] += actor == undergoer == n
        counts["both_present"] += actor < n and undergoer < n
    return counts


def prepare(stage, manifest, render):
    from scripts.etym.prepare_finite_subjects import blocks

    seen = {}
    summaries = {}
    with packed(stage / LOCATORS) as locators:
        for split in SPLITS:
            table = WordTable(render)
            rows = []
            for name, info in manifest.items():
                if info["split"] != split:
                    continue
                sentences, verbs, labels = Counter(), Counter(), Counter()
                for offset, blob in blocks(RAW / name):
                    lines = blob.decode().splitlines()
                    fields = [v for s in lines if (v := s.split("\t"))[0].isdigit()]
                    n = len(fields)
                    nv = sum(f[3] == "VERB" for f in fields)
                    sentences["seen"] += 1
                    verbs["seen"] += nv
                    if not 3 <= n <= 80:
                        sentences["word_count"] += 1
                        verbs["word_count"] += nv
                        continue
                    if not nv:
                        sentences["no_verb"] += 1
                        continue
                    cases, excluded = arguments(fields)
                    verbs.update(excluded)
                    if not cases:
                        sentences["no_eligible_predicate"] += 1
                        continue
                    try:
                        ids = [table.encode(f[1]) for f in fields]
                    except ValueError as err:
                        if str(err) != "Word has no visible glyph" and not str(
                            err
                        ).startswith("No installed font contains "):
                            raise
                        sentences["unrenderable"] += 1
                        verbs["unrenderable"] += len(cases)
                        continue
                    ink = sha256(b"".join(table.hashes[w] for w in ids)).hexdigest()
                    if ink in seen:
                        reason = "duplicate_in_" + seen[ink]
                        sentences[reason] += 1
                        verbs[reason] += len(cases)
                        continue
                    seen[ink] = split
                    (sid,) = [
                        s.removeprefix("# sent_id = ")
                        for s in lines
                        if s.startswith("# sent_id = ")
                    ]
                    addr = f"{info['corpus']}/{split}/{sid}"
                    rows.append(dict(source=addr, words=ids, predicates=cases))
                    locators.write(
                        line(
                            dict(
                                source=addr,
                                file=name,
                                offset=offset,
                                length=len(blob),
                                sha256=sha256(blob).hexdigest(),
                                ink_sha256=ink,
                                words=n,
                                predicates=[case[0] for case in cases],
                            )
                        )
                    )
                    sentences["kept"] += 1
                    verbs["kept"] += len(cases)
                    labels.update(role_counts(cases, n))
                for counts in (sentences, verbs):
                    if sum(counts.values()) != 2 * counts["seen"]:
                        raise ValueError(f"Unaccounted exclusions in {name}")
                summaries[name] = dict(
                    sentences=sentences, predicates=verbs, labels=labels
                )
            table.archive(stage / f"{split}.zip", rows)
    return summaries


def verify(manifest, receipt, directory, locators, render):
    """Recount actual archive cases against raw byte locators and exact pictured pages."""
    if manifest != receipt["sources"] or sha(locators) != receipt["locators_sha256"]:
        raise ValueError("Changed source manifest or locators")
    checked = set()
    case_count = 0
    source_ids = set()

    with ExitStack() as stack:
        raw = {name: stack.enter_context((RAW / name).open("rb")) for name in manifest}
        locs = map(json.loads, stack.enter_context(gzip.open(locators)))
        for split in SPLITS:
            if sha(directory / f"{split}.zip") != receipt["archives_sha256"][split]:
                raise ValueError(f"Changed {split} archive")
            labels, sentence_counts = defaultdict(Counter), Counter()
            cases = archive_samples(directory / f"{split}.zip")
            # Each distinct word is hashed once per split.
            digest_word = lru_cache(None)(lambda w: sha256(w).digest())
            for name, info in manifest.items():
                if info["split"] != split:
                    continue
                for _ in range(receipt["by_source"][name]["sentences"]["kept"]):
                    loc = next(locs)
                    src = raw[name]
                    src.seek(loc["offset"])
                    blob = src.read(loc["length"])
                    if loc["file"] != name or sha256(blob).hexdigest() != loc["sha256"]:
                        raise ValueError("Raw source locator mismatch")
                    (sid,) = [
                        v[12:].decode()
                        for v in blob.splitlines()
                        if v.startswith(b"# sent_id = ")
                    ]
                    if (
                        loc["source"] in source_ids
                        or loc["source"] != f"{info['corpus']}/{split}/{sid}"
                    ):
                        raise ValueError("Source ID mismatch")
                    source_ids.add(loc["source"])
                    tokens = [
                        cols
                        for row in blob.decode().splitlines()
                        if (cols := row.split("\t"))[0].isdigit()
                    ]
                    expected, _ = arguments(tokens)
                    if not expected or [v[0] for v in expected] != loc["predicates"]:
                        raise ValueError("Eligible predicate set differs from source")
                    page = None
                    n = loc["words"]
                    for target in expected:
                        pred = target[0]
                        case, words, p, a, u, passive, inherited = next(cases)
                        if (
                            case != f"{loc['source']}#{pred + 1}"
                            or (p, a, u, passive, inherited) != target
                            or not (
                                len(words) == n
                                and 0 <= p < n
                                and 0 <= a <= n
                                and 0 <= u <= n
                            )
                            or not isinstance(passive, bool)
                            or not isinstance(inherited, bool)
                        ):
                            raise ValueError(
                                "Invalid restored predicate address or label"
                            )
                        if page is None:
                            if tuple(render(f[1]) for f in tokens) != words:
                                raise ValueError(
                                    "Restored raster differs from pinned source"
                                )
                            page = words
                            ink = sha256(b"".join(map(digest_word, page))).hexdigest()
                            if ink != loc["ink_sha256"] or ink in checked:
                                raise ValueError("Changed or duplicate restored page")
                            checked.add(ink)
                        elif page != words:
                            raise ValueError("Inconsistent page across predicates")
                        labels[name].update(
                            role_counts([(p, a, u, passive, inherited)], n)
                        )
                        case_count += 1
                    sentence_counts[name] += 1
                stats = receipt["by_source"][name]
                if (
                    labels[name] != Counter(stats["labels"])
                    or sentence_counts[name] != stats["sentences"]["kept"]
                    or labels[name]["active"] + labels[name]["passive"]
                    != stats["predicates"]["kept"]
                ):
                    raise ValueError("Restored counts differ from receipt")
            if next(cases, None) is not None:
                raise ValueError("Unaddressed cases in archive")
            digest_word.cache_clear()
        if next(locs, None) is not None:
            raise ValueError("Extra source locators")
    return len(checked), case_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="verify the published preparation"
    )
    args = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    start = monotonic()
    manifest = sources()
    from scripts.natural_reason_data import FONTS, word
    from scripts.train_discourse_twins import single_owner

    DATA.mkdir(parents=True, exist_ok=True)
    receipt_path = PUBLIC / "preparation.json"
    with single_owner(WORK / "preparation.lock"):
        if not args.verify:
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp)
                by_source = prepare(stage, manifest, word)
                result = dict(
                    protocol_sha256=REGISTERED,
                    sources=manifest,
                    by_source=by_source,
                    archives_sha256={s: sha(stage / f"{s}.zip") for s in SPLITS},
                    locators_sha256=sha(stage / LOCATORS),
                    code_sha256=sha(Path(__file__)),
                    primary_font_sha256=sha(FONTS[0]),
                    dependencies_sha256={
                        path: sha(ROOT / path)
                        for path in (
                            "scripts/natural_reason_data.py",
                            "scripts/etym/dictionary_stream.py",
                            "scripts/etym/dictionary_parts.py",
                            "scripts/etym/prepare_finite_subjects.py",
                            "scripts/etym/audit_discourse_coverage.py",
                        )
                    },
                    labels=(
                        "Basic integer-ID syntactic words in source order, including punctuation. "
                        "Positions are zero-based. Missing equals the word count. Active labels "
                        "use nominal subject and direct object heads. Passive labels use an "
                        "obl:agent with a by case marker and the nominal subject. Unrelated "
                        "obliques and clausal subjects supply neither nominal role. Conjuncts "
                        "can inherit a nominal subject through verbal coordination across voices. "
                        "A subjectless VBN with no auxiliary can share its immediate governor's "
                        "explicit passive. Coordinated argument phrases use the labelled head. "
                        "These are dependency relations and do not establish semantic roles."
                    ),
                    deduplication=(
                        "First eligible sentence in EWT train, GUM train, EWT dev, GUM dev, "
                        "PUD test order. Compare the SHA-256 of the concatenated fixed-size "
                        "word-ink SHA-256 digests. Keep every eligible predicate on that page."
                    ),
                )
                verify(manifest, result, stage, stage / LOCATORS, word)
                if receipt_path.exists():
                    previous = read(receipt_path)
                    if result != {
                        k: v for k, v in previous.items() if k != "resources"
                    }:
                        raise ValueError("Rebuild differs from recorded preparation")
                else:
                    result["resources"] = dict(
                        cpu_cores=len(os.sched_getaffinity(0)),
                        cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                        seconds=monotonic() - start,
                        peak_rss_bytes=resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss
                        * 1024,
                    )
                PUBLIC.mkdir(parents=True, exist_ok=True)
                for split in SPLITS:
                    (stage / f"{split}.zip").replace(DATA / f"{split}.zip")
                (stage / LOCATORS).replace(PUBLIC / LOCATORS)
                if not receipt_path.exists():
                    save(stage / "preparation.json", result)
                    (stage / "preparation.json").replace(receipt_path)
        receipt = read(receipt_path)
        if receipt["protocol_sha256"] != REGISTERED or receipt["code_sha256"] != sha(
            Path(__file__)
        ):
            raise ValueError("Preparation code or registration differs")
        pages, predicates = verify(manifest, receipt, DATA, PUBLIC / LOCATORS, word)
        print(
            f"Verified five pinned sources, four archives, {pages} pages and {predicates} predicates."
        )


if __name__ == "__main__":
    main()
