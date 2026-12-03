"""Build or audit the native subject-route corpus from UD English v2.15.

Run python -m scripts.etym.prepare_subject_routes [--verify]. Supply the seven
pinned CoNLL-U files under data/raw/ud_english_roles_215/{EWT,GUM,PUD}/.
samples("train"|"EWT"|"GUM") reads just that split's two private files.
Its first seven fields follow prepare_event_arguments.samples; the last three
are donor word index, donor role and child role. Direct = (word count, None, None).
"""

import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic

from scripts.etym import prepare_event_arguments as primary
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = primary.ROOT
PUBLIC = ROOT / "references/evidence/subject_route"
DATA = ROOT / "artifacts/subject_route/data"
PROTOCOL = ROOT / "references/learned_governing_subject_protocol.md"
PROTOCOL_HASH = "c7c9b12fb6dcebf06c570dbb40e8da0c6a9fd85bbb8e49db6e2002107a7f8594"
PRIMARY_HASH = "e41255009c404ca48894e2900def8caffd97d89cac17c570f4fb82e1392013fc"
PIN_HASH = "f4d1a4101c19e57a98c7b61800b4f30a75f1f15a63fabfcc05e9b0803cc362e0"
SPLITS = ("train", "EWT", "GUM")
LOCATORS = "locators.jsonl.gz"


def sources():
    from scripts.natural_reason_data import FONTS

    prep = primary.PUBLIC / "preparation.json"
    pins = primary.PINS / "corpus.json"
    require(
        sha(PROTOCOL) == PROTOCOL_HASH
        and sha(prep) == PRIMARY_HASH
        and sha(pins) == PIN_HASH,
        "Changed registration or source pins",
    )
    receipt = read(prep)
    old = primary.sources()
    require(
        old == receipt["sources"]
        and sha(Path(primary.__file__)) == receipt["code_sha256"]
        and sha(FONTS[0]) == receipt["primary_font_sha256"]
        and sha(primary.PUBLIC / primary.LOCATORS) == receipt["locators_sha256"]
        and all(sha(ROOT / p) == h for p, h in receipt["dependencies_sha256"].items()),
        "Changed primary corpus, locator, labels or renderer",
    )
    pins = read(pins)
    files = {name: info for name, info in old.items() if info["split"] == "train"}
    for split in SPLITS[1:]:
        name = f"{split}/en_{split.lower()}-ud-test.conllu"
        digest = pins["files"][name]
        require(sha(primary.RAW / name) == digest, f"Changed official test file {name}")
        files[name] = dict(
            split=split, corpus=split, revision=pins["revisions"][split], sha256=digest
        )
    return receipt, old, files


def source_pages(name):
    from scripts.etym.prepare_finite_subjects import blocks

    for offset, blob in blocks(primary.RAW / name):
        lines = blob.decode().splitlines()
        (sid,) = [s[12:] for s in lines if s.startswith("# sent_id = ")]
        fields = [f for s in lines if (f := s.split("\t"))[0].isdigit()]
        yield offset, blob, sid, fields


def ink_hasher(render):
    @lru_cache(None)
    def word_hash(form):
        pixels = render(form)
        if not pixels:
            raise ValueError("Word has no visible glyph")
        return sha256(pixels).digest()

    def page_hash(fields):
        try:
            return sha256(b"".join(word_hash(f[1]) for f in fields)).hexdigest()
        except ValueError as exc:
            if str(exc) == "Word has no visible glyph" or str(exc).startswith(
                "No installed font contains "
            ):
                return None
            raise

    return page_hash


def primary_inks(old, page_hash):
    """Index even primary sentences that supplied no fitted/evaluated event."""
    owners, coverage = {}, {}
    for name in old:
        stats = coverage[name] = Counter()
        for _, _, _, fields in source_pages(name):
            ink = page_hash(fields)
            stats["seen"] += 1
            if ink is None:
                stats["unrenderable"] += 1
            else:
                stats["renderable"] += 1
                if ink not in owners:
                    owners[ink] = name
                    stats["first_occurrence"] += 1
    with gzip.open(primary.PUBLIC / primary.LOCATORS) as records:
        for loc in map(json.loads, records):
            require(
                loc["ink_sha256"] in owners,
                "Primary exclusion index lost a fitted page",
            )
    return owners, coverage


def routes(fields, cases):
    """Use only the immediate basic head; the primary extractor decides eligibility."""
    eligible = {v: (a, u, passive) for v, a, u, passive, _ in cases}
    n = len(fields)
    for verb, actor, undergoer, passive, inherited in cases:
        if not inherited:
            yield n, None, None, "not_inherited"
            continue
        head = int(fields[verb][6]) - 1
        require(
            fields[verb][7].split(":")[0] == "conj"
            and 0 <= head < n
            and fields[head][3] == "VERB",
            "Inherited label lacks verbal coordination",
        )
        if head not in eligible:
            yield n, None, None, "immediate_donor_ineligible"
            continue
        donor = eligible[head]
        donor_role, child_role = int(donor[2]), int(passive)
        subject = (actor, undergoer)[child_role]
        require(
            donor[donor_role] == subject < n, "Donor and child gold subjects disagree"
        )
        yield head, donor_role, child_role, "route"


def archive_samples(directory, split):
    native = primary.archive_samples(directory / f"{split}.zip")
    with gzip.open(directory / f"{split}.routes.jsonl.gz") as stream:
        for event, (case_id, donor, donor_role, child_role) in zip(
            native, map(json.loads, stream), strict=True
        ):
            require(case_id == event[0], "Misaligned native event and route")
            yield (*event, donor, donor_role, child_role)


def samples(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown subject-route split {split!r}")
    yield from archive_samples(DATA, split)


def prepare(stage, files, old_inks, page_hash, render):
    by_source = {}
    held_seen = dict(old_inks)
    with packed(stage / LOCATORS) as locators:
        for split in SPLITS:
            table, pages = primary.WordTable(render), []
            seen = {} if split == "train" else held_seen
            with packed(stage / f"{split}.routes.jsonl.gz") as overlay:
                for name, info in files.items():
                    if info["split"] != split:
                        continue
                    pages_seen, verbs, choices = Counter(), Counter(), Counter()
                    for offset, blob, sid, fields in source_pages(name):
                        n = len(fields)
                        nv = sum(f[3] == "VERB" for f in fields)
                        pages_seen["seen"] += 1
                        verbs["seen"] += nv
                        if not 3 <= n <= 80:
                            pages_seen["word_count"] += 1
                            verbs["word_count"] += nv
                            continue
                        if not nv:
                            pages_seen["no_verb"] += 1
                            continue
                        cases, excluded = primary.arguments(fields)
                        verbs.update(excluded)
                        if not cases:
                            pages_seen["no_eligible_predicate"] += 1
                            continue
                        ink = page_hash(fields)
                        if ink is None or ink in seen:
                            reason = (
                                "unrenderable"
                                if ink is None
                                else "duplicate_in_" + seen[ink]
                            )
                            pages_seen[reason] += 1
                            verbs[reason] += len(cases)
                            continue
                        seen[ink] = name
                        partition = "train" if split == "train" else "test"
                        address = f"{info['corpus']}/{partition}/{sid}"
                        ids = [table.encode(f[1]) for f in fields]
                        pages.append(dict(source=address, words=ids, predicates=cases))
                        missing = []
                        for case, route in zip(
                            cases, routes(fields, cases), strict=True
                        ):
                            donor, donor_role, child_role, reason = route
                            verb = case[0]
                            overlay.write(
                                line(
                                    [
                                        f"{address}#{verb + 1}",
                                        donor,
                                        donor_role,
                                        child_role,
                                    ]
                                )
                            )
                            choices[reason] += 1
                            if reason == "immediate_donor_ineligible":
                                missing.append(verb)
                        locators.write(
                            line(
                                dict(
                                    source=address,
                                    file=name,
                                    offset=offset,
                                    length=len(blob),
                                    sha256=sha256(blob).hexdigest(),
                                    ink_sha256=ink,
                                    words=n,
                                    predicates=[c[0] for c in cases],
                                    immediate_donor_ineligible=missing,
                                )
                            )
                        )
                        pages_seen["kept"] += 1
                        verbs["kept"] += len(cases)
                    for counts in (pages_seen, verbs):
                        require(
                            sum(counts.values()) == 2 * counts["seen"],
                            f"Incomplete accounting in {name}",
                        )
                    by_source[name] = dict(
                        sentences=pages_seen, predicates=verbs, choices=choices
                    )
            table.archive(stage / f"{split}.zip", pages)
    return by_source


def audit_page(fields, cases, events, address, words):
    """Trace overt basic nsubj to its owner independently of the route builder."""
    labels = {case[0]: case for case in cases}
    n = len(fields)
    missing = []
    counts = Counter()
    for verb, actor, undergoer, passive, inherited in cases:
        event = next(events)
        require(
            event[:7]
            == (
                f"{address}#{verb + 1}",
                words,
                verb,
                actor,
                undergoer,
                passive,
                inherited,
            ),
            "Native sample differs from source",
        )
        donor, donor_role, child_role = event[7:]
        subject = undergoer if passive else actor
        head = int(fields[verb][6]) - 1
        if subject < n:
            require(
                fields[subject][7].split(":")[0] == "nsubj",
                "Expected a nominal subject",
            )
            owner = int(fields[subject][6]) - 1
            require(inherited == (owner != verb), "Incorrect subject inheritance flag")
            here = verb
            visited = set()
            while here != owner:
                require(
                    here not in visited and fields[here][7].split(":")[0] == "conj",
                    "Subject lies outside verbal coordination",
                )
                visited.add(here)
                here = int(fields[here][6]) - 1
                require(
                    0 <= here < n and fields[here][3] == "VERB",
                    "Invalid coordination head",
                )
        else:
            require(not inherited, "Absent inherited nominal subject")
        if inherited and head in labels:
            _, head_actor, head_undergoer, head_passive, _ = labels[head]
            require(
                donor == head
                and (donor_role, child_role) == (int(head_passive), int(passive))
                and (head_undergoer if head_passive else head_actor) == subject,
                "Wrong immediate donor, role or shared subject",
            )
            counts["route"] += 1
        else:
            require(
                (donor, donor_role, child_role) == (n, None, None),
                "Expected direct choice",
            )
            if inherited:
                missing.append(verb)
                counts["immediate_donor_ineligible"] += 1
            else:
                counts["not_inherited"] += 1
    return missing, counts


def audit(directory, locator_path, files, old_inks, page_hash, render, by_source):
    """Enumerate the source again, including eligible pages absent from the index."""
    seen_held = set(old_inks)
    ids, report = set(), {}
    with gzip.open(locator_path) as stream:
        locs = map(json.loads, stream)
        for split in SPLITS:
            events = archive_samples(directory, split)
            seen = set() if split == "train" else seen_held
            totals = report[split] = Counter()
            for name, info in files.items():
                if info["split"] != split:
                    continue
                counts, pages = Counter(), 0
                for offset, blob, sid, fields in source_pages(name):
                    if not 3 <= len(fields) <= 80:
                        continue
                    cases, _ = primary.arguments(fields)
                    if not cases:
                        continue
                    ink = page_hash(fields)
                    if ink is None or ink in seen:
                        continue
                    seen.add(ink)
                    partition = "train" if split == "train" else "test"
                    address = f"{info['corpus']}/{partition}/{sid}"
                    words = tuple(render(f[1]) for f in fields)
                    missing, choices = audit_page(fields, cases, events, address, words)
                    require(
                        address not in ids
                        and next(locs)
                        == dict(
                            source=address,
                            file=name,
                            offset=offset,
                            length=len(blob),
                            sha256=sha256(blob).hexdigest(),
                            ink_sha256=ink,
                            words=len(words),
                            predicates=[c[0] for c in cases],
                            immediate_donor_ineligible=missing,
                        ),
                        "Duplicate address or incorrect source locator",
                    )
                    ids.add(address)
                    pages += 1
                    counts.update(choices)
                stats = by_source[name]
                require(
                    pages == stats["sentences"]["kept"]
                    and counts == Counter(stats["choices"])
                    and sum(counts.values()) == stats["predicates"]["kept"],
                    "Audit count mismatch",
                )
                totals.update(counts)
                totals.update(pages=pages, events=sum(counts.values()))
            require(next(events, None) is None, "Surplus native events")
        require(next(locs, None) is None, "Surplus source locators")
    require(report["train"]["events"] == 37762, "Changed training denominator")
    return report


def run(verify):
    from scripts.natural_reason_data import word

    start = monotonic()
    prior, old, files = sources()
    page_hash = ink_hasher(word)
    old_inks, coverage = primary_inks(old, page_hash)
    DATA.mkdir(parents=True, exist_ok=True)
    receipt_path = PUBLIC / "preparation.json"
    with (DATA / ".preparation.lock").open("a") as lock, TemporaryDirectory(
        dir=DATA
    ) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = DATA if verify else Path(tmp)
        locators = PUBLIC / LOCATORS if verify else directory / LOCATORS
        previous = read(receipt_path) if verify or receipt_path.exists() else None
        stats = (
            previous["by_source"]
            if verify
            else prepare(directory, files, old_inks, page_hash, word)
        )
        hashes = {
            f"{s}{ext}": sha(directory / f"{s}{ext}")
            for s in SPLITS
            for ext in (".zip", ".routes.jsonl.gz")
        }
        require(
            hashes["train.zip"] == prior["archives_sha256"]["train"],
            "Native training archive changed",
        )
        checked = audit(directory, locators, files, old_inks, page_hash, word, stats)
        result = dict(
            release="UD English v2.15",
            protocol_sha256=PROTOCOL_HASH,
            primary_preparation_sha256=PRIMARY_HASH,
            corpus_pin_sha256=PIN_HASH,
            primary_sources=old,
            sources=files,
            by_source=stats,
            source_audit=checked,
            primary_exclusion_coverage=coverage,
            primary_distinct_inks=len(old_inks),
            primary_train_archive_sha256=prior["archives_sha256"]["train"],
            native_files_sha256=hashes,
            locators_sha256=sha(locators),
            code_sha256=sha(Path(__file__)),
            indexing="Integer CoNLL-U words in sentence order, including punctuation, from zero. "
            "An event ID ends in # and the one-based verb ID. Absent argument or direct donor "
            "equals the word count. Role 0 is actor and role 1 is undergoer. Both roles are "
            "null for a direct choice. immediate_donor_ineligible lists inherited verbs "
            "whose immediate basic head has no eligible event on the page.",
            deduplication="Exclude every renderable ink in the five primary files, then earlier "
            "admitted test inks in EWT followed by GUM source order. Ink is SHA-256 "
            "of the concatenated SHA-256 digests of native word rasters.",
            reconstruction="Place the pinned source files under data/raw/ud_english_roles_215 "
            "using the manifest paths. Run python -m scripts.etym.prepare_subject_routes "
            "to reconstruct all private archives. Add --verify to audit installed files.",
        )
        if previous is not None:
            require(
                result == {k: v for k, v in previous.items() if k != "resources"},
                "Preparation differs from published receipt",
            )
        if not verify:
            PUBLIC.mkdir(parents=True, exist_ok=True)
            result["resources"] = dict(
                cpu_cores=len(os.sched_getaffinity(0)),
                gpu_used=False,
                seconds=monotonic() - start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
            )
            save(directory / "preparation.json", result)
            for name in hashes:
                (directory / name).replace(DATA / name)
            locators.replace(PUBLIC / LOCATORS)
            if previous is None:
                (directory / "preparation.json").replace(receipt_path)
    print(json.dumps(checked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    run(args.verify)
