"""Fit the registered opening operations, freeze them, and reconstruct held authored clauses."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import fcntl
import gzip
import json
import os
import resource
import signal
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
SHARD = ROOT / "datasets/ilm_etym/en/etymology_text_00.jsonl.gz"
PROTOCOL = ROOT / "references/attested_clause_openings_protocol.md"
PAGES = ROOT / "artifacts/attested_openings/inputs/pages.json"
WORK = ROOT / "artifacts/attested_openings/fit"
MODEL = ROOT / "models/attested_openings"
PUBLIC = ROOT / "references/evidence/attested_openings/fit.json"
ORDER = "attested-optical-opening-mechanism-1|"
STOPS = ".!?"
CLOSERS = "\"'”’)]}»"
SUBJECTS = {("it",), ("its", "name")} | {
    (d, n) for d in ("the", "this") for n in ("word", "term", "expression", "name")
}
AUX = ("is", "was", "are", "were", "has been", "have been", "had been")
ORIGIN = (
    "comes",
    "come",
    "came",
    "derives",
    "derive",
    "derived",
    "originates",
    "originate",
    "originated",
    "stems",
    "stem",
    "stemmed",
    "gets its name",
    "got its name",
    "takes its name",
    "took its name",
)
QUALIFIERS = set(
    "probably possibly perhaps likely ultimately originally apparently presumably traditionally directly indirectly partly sometimes generally commonly evidently seemingly tentatively".split()
)
PARTICIPLES = set(
    "derived borrowed inherited adapted formed taken shortened contracted coined named called christened translated calqued abbreviated corrupted based adopted modeled modelled".split()
)
PREPS = (
    "from",
    "because of",
    "on account of",
    "in reference to",
    "in allusion to",
    "in honor of",
    "in honour of",
)
VERBS = sorted(
    [(tuple(v.split()), True) for v in AUX]
    + [(tuple(v.split()), False) for v in ORIGIN],
    key=lambda v: -len(v[0]),
)
PREPS = tuple(tuple(p.split()) for p in PREPS)


def digest(data):
    return sha256(data).hexdigest()


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def text_hash(s):
    return digest(s.encode())


def bucket(head):
    return int(text_hash(norm(head)), 16) % 5


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def clauses(text):
    current = []
    for w in text.split():
        current.append(w)
        if w.rstrip(CLOSERS).endswith(tuple(STOPS)):
            yield tuple(current)
            current = []
    # Only complete, punctuation-terminated authored examples supervise the fit.


def upper_initial(s):
    return s[:1].upper() + s[1:]


@dataclass(frozen=True)
class Witness:
    cut: int
    pointer: int
    cue: str


def witness(head, tokens):
    h = tuple(head.split())
    if not h or not tokens:
        return None
    folded = tuple(t.lower() for t in tokens)
    subjects = []
    if tokens[: len(h)] == h:
        subjects.append((len(h), 1))
    elif tokens[: len(h)] == (upper_initial(h[0]), *h[1:]) and len(
        upper_initial(h[0])
    ) == len(h[0]):
        subjects.append((len(h), 2))
    subjects.extend(
        (n, 0) for n in (2, 1) if folded[:n] in SUBJECTS and n <= len(tokens)
    )
    for size, pointer in subjects:
        for verb, allow_participle in VERBS:
            cut = size + len(verb)
            if folded[size:cut] != verb:
                continue
            j = cut
            while j < len(tokens) and folded[j] in QUALIFIERS:
                j += 1
            for prep in PREPS:
                if folded[j : j + len(prep)] == prep and j + len(prep) < len(tokens):
                    return Witness(cut, pointer, "preposition")
            if allow_participle and j + 1 < len(tokens) and folded[j] in PARTICIPLES:
                return Witness(cut, pointer, "participle")
    return None


@lru_cache(maxsize=1500)
def optical_word(s):
    from scripts.natural_reason_data import glyph

    parts = [glyph(ch) for ch in s]
    if not parts or not all(any(p) for p in parts):
        raise ValueError("Invisible source glyph")
    return b"".join(parts)


def native(words):
    from ilm.visual_lm.natural_reason import read_runs, picture

    raw = [optical_word(w) for w in words]
    actual = sum(read_runs(picture(raw)), [])
    if actual != raw:
        raise ValueError("Native rendering changed word boundaries")
    return actual


def pair_ink(row):
    full = row["words"]
    cut = row["cut"]
    capital = upper_initial(full[cut])
    if len(capital) != len(full[cut]):
        raise ValueError("Case change expands a glyph")
    return (
        native(row["head"].split()),
        native(full),
        native([capital, *full[cut + 1 :]]),
    )


def mine(fitter, pages, stage):
    excluded = {norm(p["source"]) for p in pages}
    withheld_heads = {norm(p["head"]) for p in pages}
    if (
        not excluded
        or len(withheld_heads) != 16
        or any(bucket(h) != 4 for h in withheld_heads)
    ):
        raise ValueError("Invalid natural panel exclusion roster")
    counts = Counter()
    buckets = Counter()
    train_text = set()
    train_heads = set()
    train_paras = set()
    seen_train = set()
    held = []
    training_ledger = stage / "training.jsonl"
    with gzip.open(SHARD, "rt", encoding="utf8") as corpus, training_ledger.open(
        "w"
    ) as out:
        for idx, r in enumerate(map(json.loads, corpus)):
            head, source = r["word"], r["text"]
            b = bucket(head)
            buckets[b] += 1
            para = norm(source)
            if para in excluded or norm(head) in withheld_heads:
                counts[f"panel_excluded_bucket_{b}"] += 1
                continue
            for ci, words in enumerate(clauses(source)):
                label = witness(head, words)
                if label is None:
                    continue
                split = "train" if b < 4 else "held"
                counts[split + "_grammar_candidates"] += 1
                sentence = " ".join(words)
                key = text_hash(norm(sentence))
                row = dict(
                    release_row=idx,
                    clause_index=ci,
                    head=head,
                    words=words,
                    cut=label.cut,
                    pointer=label.pointer,
                    cue=label.cue,
                    clause_sha=key,
                    paragraph_sha=text_hash(para),
                    family=text_hash(norm(head)),
                    bucket=b,
                )
                if b == 4:
                    held.append(row)
                    continue
                identity = (row["family"], key)
                if identity in seen_train:
                    counts["train_duplicate_family_clause"] += 1
                    continue
                try:
                    h, full, erased = pair_ink(row)
                except ValueError as e:
                    if not rendering_error(e):
                        raise
                    counts["train_unrenderable"] += 1
                    continue
                fitter.observe(h, full, label.cut, erased, label.pointer)
                counts["train_admitted"] += 1
                counts["train_" + label.cue] += 1
                counts["train_head_pointer"] += int(bool(label.pointer))
                counts["train_qualified_opening"] += int(
                    words[label.cut].lower() in QUALIFIERS
                )
                seen_train.add(identity)
                train_text.update((key, text_hash(norm(" ".join(words[label.cut :])))))
                train_heads.add(row["family"])
                train_paras.add(row["paragraph_sha"])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not train_heads or set(buckets) != set(range(5)):
        raise ValueError("Empty or incomplete shard")

    # Independently order before scoring or fitting to any held outcomes. Suppress
    # repeated originals, including the same sentence under a different head.
    def order(row):
        return text_hash(
            ORDER
            + norm(" ".join(row["words"]))
            + "\n"
            + norm(row["head"])
            + "\n"
            + row["paragraph_sha"]
        )

    distinct = set()
    selected = []
    for row in sorted(
        held, key=lambda r: (order(r), r["release_row"], r["clause_index"])
    ):
        key = row["clause_sha"]
        if row["family"] in train_heads:
            raise ValueError("Family crossed the split")
        if (
            key in train_text
            or text_hash(norm(" ".join(row["words"][row["cut"] :]))) in train_text
        ):
            counts["held_training_clause_or_erasure"] += 1
            continue
        if row["paragraph_sha"] in train_paras:
            counts["held_training_paragraph"] += 1
            continue
        if key in distinct:
            counts["held_duplicate_clause"] += 1
            continue
        try:
            pair_ink(row)
        except ValueError as e:
            if not rendering_error(e):
                raise
            counts["held_unrenderable"] += 1
            continue
        distinct.add(key)
        if len(selected) < 256:
            selected.append(dict(row, order_sha=order(row)))
    counts["held_distinct_eligible"] = len(distinct)
    counts["held_beyond_256"] = len(distinct) - len(selected)
    counts["training_families"] = len(train_heads)
    counts["training_paragraphs"] = len(train_paras)
    counts["training_distinct_full_and_erased"] = len(train_text)
    if not selected:
        raise ValueError("No eligible reconstruction pairs")
    write(stage / "holdout.json", selected)
    return dict(
        counts=counts,
        release_bucket_rows=buckets,
        excluded_roster_paragraphs=len(excluded),
        excluded_roster_families=len(withheld_heads),
    ), selected


def rendering_error(e):
    return str(e).startswith(
        (
            "No installed font contains",
            "Invisible source glyph",
            "Case change expands a glyph",
        )
    )


def reconstruct(writer, selected, stage):
    from PIL import Image
    from ilm.visual_lm.natural_reason import picture, read_runs

    counts = {
        arm: {kind: Counter() for kind in ("intact", "erased")}
        for arm in ("quotation", "pooled", "context")
    }
    ledger = []
    with ZipFile(stage / "mechanism.zip", "w") as z:
        for i, row in enumerate(selected):
            head, full, erased = pair_ink(row)
            cut = row["cut"]

            # Read the protected suffix from its own saved, original raster.
            def store(name, groups):
                if len(groups) != 1 or not groups[0]:
                    raise ValueError("Mechanism expects one nonempty authored clause")
                buffer = BytesIO()
                picture(groups[0]).save(buffer, format="PNG", compress_level=2)
                blob = buffer.getvalue()
                member = f"{i:03d}/{name}.png"
                z.writestr(member, blob)
                with Image.open(BytesIO(z.read(member))) as saved:
                    restored = [sum(read_runs(saved), [])]
                if restored != groups:
                    raise ValueError("Saved PNG did not round-trip")
                return restored, digest(blob)

            original, full_sha = store("original", [full])
            _, head_sha = store("head", [head])
            _, erased_sha = store("erased", [erased])
            suffix, suffix_sha = store("source_suffix", [full[cut:]])
            tail = suffix[0]
            if len(writer.group(full)) != 1 or len(writer.group(erased)) != 1:
                raise ValueError("Text and optical punctuation partitions disagree")
            rec = dict(
                order_sha=row["order_sha"],
                original=full_sha,
                erased=erased_sha,
                head=head_sha,
                source_suffix=suffix_sha,
                cut=cut,
                protected_words=len(tail),
                outputs={},
            )
            for kind, inp in (("erased", erased), ("intact", full)):
                for arm in counts:
                    groups, meta = (
                        ([inp], {})
                        if arm == "quotation"
                        else writer.answer(head, inp, arm)
                    )
                    actual, sha = store(kind + "-" + arm, groups)
                    words = sum(actual, [])
                    ending = words[-len(tail) :]
                    # The first surviving glyph may legitimately be recased; every
                    # remaining pixel, including the rest of that word, is protected.
                    suffix_ok = (
                        len(ending) == len(tail)
                        and ending[0][1024:] == tail[0][1024:]
                        and ending[1:] == tail[1:]
                    )
                    prefix_ok = (
                        len(actual) == 1
                        and len(words) >= len(tail)
                        and words[: -len(tail)] == full[:cut]
                        and ending[0][:1024] == tail[0][:1024]
                    )
                    exact = actual == original
                    if exact != (prefix_ok and suffix_ok):
                        raise ValueError("Opening/suffix decomposition failed")
                    scores = dict(
                        exact=int(exact),
                        opening=int(prefix_ok),
                        protected_suffix=int(suffix_ok),
                        original_suffix_including_case=int(ending == tail),
                        unchanged_input=int(actual == [inp]),
                    )
                    counts[arm][kind].update(cases=1, **scores)
                    rec["outputs"][kind + "-" + arm] = dict(
                        sha256=sha, meta=meta, **scores
                    )
            ledger.append(rec)
    write(stage / "mechanism.json", ledger)
    return counts


def run():
    from ilm.visual_lm.attested_openings import OpeningWriter, OpeningFit, CHECKPOINT
    from scripts.natural_reason_data import QUESTION

    if (
        digest(SHARD.read_bytes())
        != "86aa4cfe5b478a2025b958a9c8b7de19dacf43da32ac25e5e716e11349dbbb9e"
    ):
        raise ValueError("Shard pin mismatch")
    if (
        digest(PROTOCOL.read_bytes())
        != "bfeb3f52c336ce35a71cf6c3bac9ac88a70b361486c327634441b428fd20a946"
    ):
        raise ValueError("Protocol pin mismatch")
    previous = PAGES.read_bytes()
    pages = json.loads(previous)
    roster_receipt = PUBLIC.with_name("inputs.json")
    if digest(previous) != json.loads(roster_receipt.read_bytes())[
        "pages_sha256"
    ] or Counter(p["version"] for p in pages) != {"natural": 16, "changed": 8}:
        raise ValueError("Incomplete or unsealed roster")
    bindings = {
        str(p.relative_to(ROOT)): digest(p.read_bytes())
        for p in (
            SHARD,
            PROTOCOL,
            roster_receipt,
            Path(__file__).resolve(),
            ROOT / "ilm/visual_lm/attested_openings.py",
            ROOT / "scripts/natural_reason_data.py",
            ROOT / "ilm/visual_lm/natural_reason.py",
            ROOT / "scripts/etym/dictionary_stream.py",
            ROOT / "scripts/etym/dictionary_parts.py",
        )
    }
    bindings[str(PAGES.relative_to(ROOT))] = digest(previous)
    PUBLIC.parent.mkdir(exist_ok=True, parents=True)
    MODEL.mkdir(exist_ok=True, parents=True)
    if PUBLIC.exists():
        raise FileExistsError("Completed opening fit already exists")
    with TemporaryDirectory(dir=WORK) as folder:
        stage = Path(folder)
        fitter = OpeningFit(set(native(STOPS)), set(native(CLOSERS)))
        start = time.monotonic()
        population, selected = mine(fitter, pages, stage)
        fitter.save(stage)
        fit_seconds = time.monotonic() - start
        ck = digest((stage / CHECKPOINT).read_bytes())
        writer = OpeningWriter(stage)
        measured = reconstruct(writer, selected, stage)
        if (
            PAGES.read_bytes() != previous
            or digest((stage / CHECKPOINT).read_bytes()) != ck
        ):
            raise ValueError("Frozen roster or fitted model changed")
        if (MODEL / CHECKPOINT).exists() and digest(
            (MODEL / CHECKPOINT).read_bytes()
        ) != ck:
            raise FileExistsError("A different checkpoint is already present")
        files = ("training.jsonl", "holdout.json", "mechanism.zip", "mechanism.json")
        receipt = dict(
            **population,
            question=QUESTION,
            bindings=bindings,
            checkpoint_sha256=ck,
            checkpoint=str((MODEL / CHECKPOINT).relative_to(ROOT)),
            checkpoint_bytes=(stage / CHECKPOINT).stat().st_size,
            training_pairs=population["counts"]["train_admitted"],
            holdout_pairs=len(selected),
            mechanism=measured,
            observations_per_pair=2,
            keys_by_context_words=dict(Counter(len(k) // 32 for k in fitter.tables)),
            distinct_operations=len(
                {a for counts in fitter.tables.values() for a in counts}
            ),
            observed_upper_pairs=len(fitter.upper),
            observed_lower_pairs=len(fitter.lower),
            private_files={n: digest((stage / n).read_bytes()) for n in files},
            exclusions="Every panel family and normalized paragraph is excluded from both sets. Mechanism excludes fitting families, paragraphs and exact normalized authored or erased training clauses.",
            selection=ORDER
            + " + normalized authored clause + LF + normalized head + LF + normalized paragraph SHA-256; ascending full SHA-256, then release and clause index.",
            grammar=dict(
                subjects=[
                    "own headword (literal or initial capital)",
                    *sorted(" ".join(s) for s in SUBJECTS),
                ],
                auxiliaries=AUX,
                origin_verbs=ORIGIN,
                prepositions=[" ".join(s) for s in PREPS],
                participles=sorted(PARTICIPLES),
                retained_modifiers=sorted(QUALIFIERS),
            ),
            method="For paired intact and erased observations, choose the empirical modal edit at the longest observed prefix of up to three pictured words. The pooled control uses the first word only. Ties prefer identity. Unknown openings copy the input. Prefix pixels are attested literals or a live head pointer. Capitalization uses observed reversible first-glyph pairs.",
            suffix="Tail from the original authored clause, after the deletion site. Protected pixels exclude only its first glyph, which can change case. The whole original suffix including case is also scored.",
            punctuation="Split after words ending in depicted . ! ? optionally followed by closing punctuation. Keep trailing text as a group in inference. Only terminated clauses supervise training.",
            fit_and_mining_seconds=fit_seconds,
            elapsed_seconds=time.monotonic() - START,
            cpu_seconds=time.process_time() - CPU_START,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            nice=os.getpriority(os.PRIO_PROCESS, 0),
            address_space_ceiling_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            wall_ceiling_seconds=1800,
        )
        write(stage / "fit.json", receipt)
        for n in files:
            (stage / n).replace(WORK / n)
        (stage / CHECKPOINT).replace(MODEL / CHECKPOINT)
        (stage / "fit.json").replace(PUBLIC)
        print(
            json.dumps(
                {
                    k: receipt[k]
                    for k in (
                        "training_pairs",
                        "holdout_pairs",
                        "mechanism",
                        "elapsed_seconds",
                        "peak_rss_bytes",
                    )
                }
            )
        )


if __name__ == "__main__":
    START = time.monotonic()
    CPU_START = time.process_time()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(
        resource.RLIMIT_AS, (min(x for x in (soft, hard, 4 << 30) if x >= 0), hard)
    )
    signal.alarm(1800)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
    finally:
        os.close(fd)
