"""Freeze WikiSplit tune inputs, predict from native PNGs, then open references for scoring.

Run from the repository root: python -m scripts.evaluate_visual_clause_split prepare|evaluate.
The two source-selection panels are reported separately and share one masked entry per case.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (min(x for x in (soft, hard, 8 << 30) if x >= 0), hard))

from ilm.visual_lm.natural_reason import CELL, picture, read_runs, row_picture
from scripts.fit_grounded_optical_rewrite import as_png, file_hash, raster, write_json, Pictures
from scripts.natural_reason_data import ROOT, FONTS, word, glyph

NAME = "visual_clause_split"
WORK = ROOT / "artifacts" / NAME / "eval"
EVIDENCE = ROOT / "references/evidence" / NAME
MODEL = ROOT / "models" / NAME
PROTOCOL = ROOT / "references/visual_clause_split_protocol.md"
TUNE = ROOT / "data/wiki_split_source/tune.tsv"
VALID = TUNE.with_name("validation.tsv")
ASSET = ROOT / "data/asset_valid/asset.valid.orig"
INPUTS = {
    TUNE: "67118f483438fc9f0ba12e63dc37f0eeff8bbad1873157509ced7e3e46582312",
    VALID: "63931ff45b7d95d60480bdcd466d69894fc02a0ec975cab8d0955e9b8cceb922",
    ASSET: "83dca90b5c53365a9c4a70222aed129c6df3c3f6b5da82ee94312e179b93fff1",
}
PROTOCOL_HASH = "1bde6846404db68c6b6db24d49b77ef1a333cd2e6646832e5593720f04600ff5"
PREFIX = "two-visual-clauses-1|"
ARMS = ("copy", "comma", "literal", "referent")


def digest(blob):
    return sha256(blob).hexdigest()


def normalized(text):
    return " ".join(text.casefold().split())


def load(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def source_rows(path):
    """Discard everything after the first tab without decoding the target."""
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            column, sep, _ = line.partition(b"\t")
            if not sep or not column.strip():
                raise ValueError(f"Invalid source field at {path.name}:{index}")
            yield index, column.decode("utf-8")


def tokens(text):
    parts = text.split()
    ink = [word(s) for s in parts]
    if any(len(w) != len(s) * CELL**2 for s, w in zip(parts, ink, strict=True)):
        raise ValueError("A token contains an invisible character")
    return ink


def groups_from_png(blob):
    """A white 32-pixel line is a sentence break. Nonempty wrapped lines concatenate."""
    groups = [[]]
    for row in read_runs(raster(blob)):
        if row:
            groups[-1].extend(row)
        elif groups[-1]:
            groups.append([])
        else:
            raise ValueError("Leading or adjacent blank line")
    if not groups[-1]:
        raise ValueError("Trailing blank line or empty page")
    return groups


def grouped_picture(groups):
    if not groups or not all(groups):
        raise ValueError("Empty sentence group")
    rows = []
    for group in groups:
        if rows:
            rows.append([])
        rows.extend(read_runs(picture(group)))
    return row_picture(rows)


@contextmanager
def exclusive():
    WORK.mkdir(parents=True, exist_ok=True)
    # Lock the evaluation directory itself, without a second worker or a stale lockfile.
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def publish(tmp, private_files, receipt, receipt_name):
    # Receipt is the completion marker. Interrupted unpublished staging is reproducible.
    for name in private_files:
        (tmp / name).replace(WORK / name)
    write_json(tmp / receipt_name, receipt)
    (tmp / receipt_name).replace(EVIDENCE / receipt_name)


def prepare():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    check(PROTOCOL, PROTOCOL_HASH)
    for path, sha in INPUTS.items():
        check(path, sha)
    if (EVIDENCE / "sources.json").exists():
        receipt = load(EVIDENCE / "sources.json")
        for name, expected in receipt["files"].items():
            check(WORK / name, expected)
        return receipt
    asset_lines = ASSET.read_text().splitlines()
    asset = {normalized(s) for s in asset_lines}
    validation = [normalized(s) for _, s in source_rows(VALID)]
    old = set(validation) | asset
    first, status, all_tune = {}, Counter(), set()
    for i, text in source_rows(TUNE):
        key = normalized(text)
        all_tune.add(key)
        if key in old:
            status["old_source"] += 1
        elif not 8 <= len(text.split()) <= 100:
            status["length_ineligible"] += 1
        elif key in first:
            status["duplicate_eligible"] += 1
        else:
            first[key] = (i, text)
            status["distinct_eligible"] += 1
    selected = sorted(first, key=lambda k: digest((PREFIX + k).encode()))[:256]
    if len(selected) != 256:
        raise ValueError("Too few distinct eligible inputs")
    rows, locators = [], []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(tmp / "inputs.zip", "w") as archive:
            images = Pictures(archive)
            for rank, key in enumerate(selected):
                i, text = first[key]
                case = f"tune/{rank:03d}"
                ink = tokens(text)
                blob = as_png(picture(ink))
                if groups_from_png(blob) != [ink]:
                    raise ValueError(f"Source PNG roundtrip failed at {case}")
                name = images.put(case + "/source.png", blob)
                loc = dict(
                    case=case,
                    row=i,
                    normalized_sha256=digest(key.encode()),
                    order_sha256=digest((PREFIX + key).encode()),
                    words=len(ink),
                )
                rows.append(dict(**loc, text=text, member=name, png=images.hashes[name]))
                locators.append(loc)
        write_json(tmp / "inputs.json", rows)
        files = {n: file_hash(tmp / n) for n in ["inputs.json", "inputs.zip"]}
        receipt = dict(
            schema=1,
            protocol=PROTOCOL_HASH,
            upstream="80f5bddf42d1a68201b7b107ee4b8d86d82e9fde",
            inputs={p.name: h for p, h in INPUTS.items()},
            normalization="casefold then whitespace split/join",
            order_prefix=PREFIX,
            row_index_base=0,
            tune_rows=sum(status.values()),
            tune_distinct=len(all_tune),
            classification=dict(status),
            validation_rows=len(validation),
            validation_distinct=len(set(validation)),
            asset_rows=len(asset_lines),
            asset_distinct=len(asset),
            old_union=len(old),
            old_intersection=len(set(validation) & asset),
            tune_old_intersection=len(all_tune & old),
            eligible_unselected=len(first) - len(rows),
            selected=len(rows),
            locators=locators,
            files=files,
        )
        publish(tmp, files, receipt, "sources.json")
    return receipt


RANKING = ROOT / "references/visual_clause_split_ranking.md"
RANKING_HASH = "9a3f4c6fc1d749935dbd17ab9f530e04ea9480d2344258f369d1b733f3887f3c"
TRAIN = TUNE.with_name("train.tsv.zip")
TRAIN_HASH = "42234243209fbb8f11405372284d634728faf47eafd5799cefb932c06c7b3a54"


def comma_control(src):
    commas = [i for i in range(1, len(src) - 1) if src[i] == word(",")]
    if not commas:
        return [src], {"comma_index": None}
    # Before and after counts are i and n-i-1, respectively.
    i = min(commas, key=lambda j: (abs(2 * j + 1 - len(src)), j))
    after = src[i + 1 :].copy()
    first = after[0][: CELL**2]
    for letter in "abcdefghijklmnopqrstuvwxyz":
        if first == glyph(letter):
            after[0] = glyph(letter.upper()) + after[0][CELL**2 :]
            break
    return [src[:i] + [word(".")], after], {"comma_index": i}


class Readback:
    """Label emitted ink using input spellings and cell pixels, independently of references."""

    def __init__(self, sources):
        spellings = {t for s in sources for t in s["text"].split()} | {"."}
        self.words = defaultdict(set)
        self.chars = defaultdict(set)
        alphabet = set("".join(spellings)) | {chr(i) for i in range(33, 127)}
        for ch in alphabet:
            self.chars[glyph(ch)].add(ch)
        for t in spellings:
            self.words[word(t)].add(t)

    def decode(self, groups, source):
        local = defaultdict(set)
        for t in source.split():
            local[word(t)].add(t)
        lines = []
        for g in groups:
            line = []
            for w in g:
                options = local.get(w) or self.words.get(w)
                if options:
                    if len(options) != 1:
                        raise ValueError(f"Ambiguous token in readback: {sorted(options)}")
                    text = next(iter(options))
                else:
                    cells = [self.chars[w[i : i + CELL**2]] for i in range(0, len(w), CELL**2)]
                    if any(len(chars) != 1 for chars in cells):
                        raise ValueError(f"Unidentified or ambiguous emitted word image: {digest(w)}")
                    text = "".join(next(iter(chars)) for chars in cells)
                if word(text) != w:
                    raise ValueError("Readback spelling failed to reproduce a word image")
                line.append(text)
            lines.append(" ".join(line))
        return lines


def panels_for(ledger):
    unselected = [r["case"] for r in ledger[:24]]
    different = [r["case"] for r in ledger if r["arms"]["literal"]["png"] != r["arms"]["referent"]["png"]]
    disagreement = different[:24]
    return dict(
        unselected=unselected,
        disagreement=disagreement,
        overlap=[c for c in unselected if c in disagreement],
        disagreement_population=len(different),
    )


def freeze_predictions(cohort, bindings):
    from ilm.visual_lm.clause_split import ClauseSplitter

    models = {arm: ClauseSplitter(MODEL, arm) for arm in ("literal", "referent")}
    rows = load(WORK / "inputs.json")
    reader = Readback(rows)
    ledger, masked = [], []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(WORK / "inputs.zip") as zin, ZipFile(tmp / "emissions.zip", "w") as zout:
            outputs = Pictures(zout)
            if zin.namelist() != [r["member"] for r in rows]:
                raise ValueError("Input archive differs from frozen locators")
            for row in rows:
                case = row["case"]
                blob = zin.read(row["member"])
                if digest(blob) != row["png"]:
                    raise ValueError(f"Source digest changed at {case}")
                original = groups_from_png(blob)
                if original != [tokens(row["text"])]:
                    raise ValueError(f"Input runs changed at {case}")
                (source_label,) = reader.decode(original, row["text"])
                arms, choices = {}, {}
                for arm in ARMS:
                    if arm == "copy":
                        pred, meta = original, {}
                    elif arm == "comma":
                        pred, meta = comma_control(original[0])
                    else:
                        pred, meta = models[arm].answer(raster(blob))
                    emitted = as_png(grouped_picture(pred))
                    actual = groups_from_png(emitted)
                    if actual != pred or as_png(grouped_picture(actual)) != emitted:
                        raise ValueError(f"Output failed native PNG roundtrip: {case}/{arm}")
                    if arm == "copy" and emitted != blob:
                        raise ValueError(f"Copy control changed the source PNG at {case}")
                    sentences = reader.decode(actual, row["text"])
                    if [tokens(s) for s in sentences] != actual:
                        raise ValueError(f"Non-reversible sentence readback: {case}/{arm}")
                    name = outputs.put(f"{case}/{arm}.png", emitted)
                    png = outputs.hashes[name]
                    rid = digest((NAME + "|" + case + "|" + png).encode())[:24]
                    if choices.setdefault(rid, sentences) != sentences:
                        raise ValueError("Opaque choice ID collision")
                    arms[arm] = dict(
                        member=name,
                        png=png,
                        id=rid,
                        sentences=len(actual),
                        words=sum(map(len, actual)),
                        metadata=meta,
                    )
                ledger.append(dict(case=case, row=row["row"], source_png=row["png"], arms=arms))
                masked.append(dict(case=case, source=source_label, choices=dict(sorted(choices.items()))))
        panels = panels_for(ledger)
        wanted = set(panels["unselected"] + panels["disagreement"])
        blind = [q for q in masked if q["case"] in wanted]
        if len({k for q in blind for k in q["choices"]}) != sum(len(q["choices"]) for q in blind):
            raise ValueError("Opaque IDs must be distinct across cases")
        write_json(tmp / "ledger.json", ledger)
        write_json(tmp / "panels.json", panels)
        write_json(tmp / "blind.json", blind)
        files = {
            n: file_hash(tmp / n) for n in ("emissions.zip", "ledger.json", "panels.json", "blind.json")
        }
        freeze = dict(
            bindings=bindings,
            files=files,
            inputs=cohort["files"],
            outputs=len(ledger) * len(ARMS),
            audit="Native PNG decoded to the exact input or emitted sentence groups and back",
            review_cases=len(blind),
            review_choices=sum(len(q["choices"]) for q in blind),
        )
        write_json(tmp / "prediction_freeze.json", freeze)
        for name in [*files, "prediction_freeze.json"]:
            (tmp / name).replace(WORK / name)
    return freeze


def reference_groups(target):
    parts = target.split("<::::>")
    if len(parts) != 2 or not all(s.strip() for s in parts):
        return None, "not_two_nonempty_sentences"
    try:
        return [tokens(s) for s in parts], None
    except ValueError:
        return None, "unrenderable_word"


def reference_support(src, ref):
    """Compute both registered maximal-flank alignment and existence over all legal flanks."""
    n = len(src)
    size = sum(map(len, ref)) + 1  # the break occupies one target-middle item
    left = 0
    while left < min(n, len(ref[0])) and src[left] == ref[0][left]:
        left += 1
    right = 0
    while right < min(n, len(ref[1])) and src[-right - 1] == ref[1][-right - 1]:
        right += 1
    suffix = min(right, n - left)
    old, new = n - left - suffix, size - left - suffix
    if size - 1 > 100:
        reason = "reference_over_100_words"
    elif min(left, suffix) < 3:
        reason = "fewer_than_three_flank_words"
    elif old > 8 or new > 12:
        reason = "middle_exceeds_limit"
    else:
        reason = "supported"
    feasible = (
        size - 1 <= 100 and min(left, right) >= 3 and max(6, n - 8, size - 12) <= min(n, left + right)
    )
    if reason == "supported" and not feasible:
        raise ValueError("Feasibility and registered alignment disagree")
    return dict(
        registered=reason,
        general=feasible,
        prefix=left,
        suffix=suffix,
        source_middle=old,
        target_middle_including_break=new,
    )


def selected_targets(rows, freeze):
    # This is the only function decoding any tune target, called after the prediction freeze.
    check(WORK / "emissions.zip", freeze["files"]["emissions.zip"])
    check(TUNE, INPUTS[TUNE])
    wanted = {r["row"]: r for r in rows}
    targets = {}
    with TUNE.open("rb") as stream:
        for i, line in enumerate(stream):
            if i not in wanted:
                continue
            src, target = line.rstrip(b"\r\n").split(b"\t", 1)
            if src.decode() != wanted[i]["text"] or b"\t" in target:
                raise ValueError(f"Invalid registered target locator at row {i}")
            targets[i] = target.decode()
    if set(targets) != set(wanted):
        raise ValueError("Missing held references")
    return targets


def score(freeze):
    rows, ledger = load(WORK / "inputs.json"), load(WORK / "ledger.json")
    targets = selected_targets(rows, freeze)
    metrics = {
        a: Counter(
            total=0,
            one_sentence=0,
            two_sentences=0,
            other_sentence_count=0,
            changed_png=0,
            exact_first_group_of_two=0,
            exact_second_group_of_two=0,
            exact_two_sentence_match=0,
            exact_supported=0,
            exact_unsupported=0,
        )
        for a in ARMS
    }
    support_counts, scores = Counter(), []
    general_count = 0
    with ZipFile(WORK / "inputs.zip") as inputs, ZipFile(WORK / "emissions.zip") as outputs:
        names = [r["arms"][a]["member"] for r in ledger for a in ARMS]
        if outputs.namelist() != names or len(set(names)) != len(rows) * 4:
            raise ValueError("Unexpected native PNG inventory")
        for row, record in zip(rows, ledger, strict=True):
            if (row["case"], row["row"]) != (record["case"], record["row"]):
                raise ValueError("Scores not aligned to inputs")
            src_blob = inputs.read(row["member"])
            if digest(src_blob) != row["png"]:
                raise ValueError("Archived source PNG mismatch")
            (src,) = groups_from_png(src_blob)
            target = targets[row["row"]]
            ref, error = reference_groups(target)
            sup = dict(registered=error, general=False) if error else reference_support(src, ref)
            support_counts[sup["registered"]] += 1
            general_count += int(sup["general"])
            arms = {}
            for a in ARMS:
                info = record["arms"][a]
                raw = outputs.read(info["member"])
                if digest(raw) != info["png"]:
                    raise ValueError(f"Archived PNG mismatch at {row['case']}/{a}")
                groups = groups_from_png(raw)
                if len(groups) != info["sentences"] or sum(map(len, groups)) != info["words"]:
                    raise ValueError("Archived sentence boundaries differ from ledger")
                two = len(groups) == 2
                hits = [bool(ref and two and groups[j] == ref[j]) for j in range(2)]
                exact = groups == ref
                if exact != all(hits):
                    raise ValueError("Whole-revision comparison differs from both ordered groups")
                m = metrics[a]
                m["total"] += 1
                m[{1: "one_sentence", 2: "two_sentences"}.get(len(groups), "other_sentence_count")] += 1
                m["changed_png"] += raw != src_blob
                m["exact_first_group_of_two"] += hits[0]
                m["exact_second_group_of_two"] += hits[1]
                m["exact_two_sentence_match"] += exact
                m["exact_supported" if sup["general"] else "exact_unsupported"] += exact
                arms[a] = dict(group_matches=hits, exact=exact)
            scores.append(
                dict(case=row["case"], target_sha256=digest(target.encode()), support=sup, arms=arms)
            )
    return scores, dict(
        arms=metrics,
        references=len(rows),
        registered_support=dict(support_counts),
        general_supported=general_count,
        general_unsupported=len(rows) - general_count,
    )


def training_members():
    """Independently reconstruct release-order membership using column one for tune exclusion."""
    check(TRAIN, TRAIN_HASH)
    held = {normalized(s) for _, s in source_rows(TUNE)}
    seen = set()
    with ZipFile(TRAIN) as archive, archive.open("train.tsv") as stream:
        for index, raw in enumerate(stream):
            row = raw.rstrip(b"\r\n")
            source, sep, _ = row.partition(b"\t")
            if not sep:
                raise ValueError(f"Missing training field at {index}")
            family = normalized(source.decode("utf-8"))
            identity = digest(row)
            if family in held or identity in seen:
                continue
            seen.add(identity)
            yield index, identity, digest(family.encode())
            if len(seen) == 100000:
                return
    raise ValueError("Training archive ran out before the registered cohort was full")


def training_bindings():
    receipt_path = EVIDENCE / "fit.json"
    fit = load(receipt_path)
    weights = MODEL / "operations.zip"
    check(weights, fit["weights"])
    check(RANKING, RANKING_HASH)
    check(PROTOCOL, PROTOCOL_HASH)
    check(EVIDENCE / "sources.json", "16d5c258e748549804ced5c2552332968f8508919a8ba73afd6aa9403a4fb6c0")
    registration = WORK.parent / "training/registration.json"
    check(registration, "4ad3af8b46f3b22f59fbdb02dd1dd19d5463e9cb8450505b5f46fb3603763492")
    if fit["bindings"] != load(registration):
        raise ValueError("Completed fit differs from the pre-fit ranking and implementation bindings")
    if (
        fit["upstream"] != "80f5bddf42d1a68201b7b107ee4b8d86d82e9fde"
        or fit["upstream_sha256"] != {"train.tsv.zip": TRAIN_HASH, "tune.tsv": INPUTS[TUNE]}
        or fit["cpu_affinity_count"] > 2
        or fit["memory_limit_bytes"] > 8 << 30
    ):
        raise ValueError("Wrong fit inputs or resource bounds")
    check(FONTS[0], fit["primary_font"])
    for name, expected in fit["bindings"].items():
        check(ROOT / name, expected)
    private = WORK.parent / "training"
    rows_path = private / "rows.jsonl.gz"
    check(rows_path, fit["private_training_files"][rows_path.name])
    column = sha256()
    for _, source in source_rows(TUNE):
        column.update(source.encode() + b"\n")
    tune = fit["tune_source_only"]
    if (
        tune["first_column_sha256"] != column.hexdigest()
        or tune["rows"] != 5000
        or tune["families"] != len({normalized(s) for _, s in source_rows(TUNE)})
    ):
        raise ValueError("Tune exclusion pool differs from the source-only registration")
    counts, families, ordered = Counter(), set(), sha256()
    with gzip.open(rows_path, "rt", encoding="utf-8") as stream:
        for rank, (item, line) in enumerate(zip(training_members(), stream, strict=True), 1):
            index, identity, family = item
            r = json.loads(line)
            if (r["rank"], r["release_row"], r["row_sha256"], r["family"]) != (
                rank,
                index + 1,
                identity,
                family,
            ):
                raise ValueError(f"Training ledger differs at rank {rank}")
            counts[r["status"]] += 1
            families.add(family)
            ordered.update(bytes.fromhex(identity))
    train = fit["training"]
    if (
        counts.total() != train["selected_rows"]
        or counts.total() != 100000
        or dict(counts) != train["outcomes"]
        or len(families) != train["distinct_source_families"]
        or ordered.hexdigest() != train["ordered_row_digest"]
    ):
        raise ValueError("Reconstructed training membership does not match fit")
    return dict(
        fit=file_hash(receipt_path),
        weights=file_hash(weights),
        protocol=PROTOCOL_HASH,
        ranking=RANKING_HASH,
        training_registration=file_hash(registration),
        evaluator=file_hash(Path(__file__)),
        sources=file_hash(EVIDENCE / "sources.json"),
        training_rows_sha256=file_hash(rows_path),
        training_rows=counts.total(),
        training_families=len(families),
        training_tune_overlap=0,
        ordered_row_digest=ordered.hexdigest(),
    )


def evaluate():
    cohort = prepare()
    bindings = training_bindings()
    if (EVIDENCE / "emissions.json").exists():
        receipt = load(EVIDENCE / "emissions.json")
        if receipt["bindings"] != bindings:
            raise ValueError("Frozen results belong to different inputs or weights")
        for name, expected in receipt["files"].items():
            check(WORK / name, expected)
        return receipt
    freeze_path = WORK / "prediction_freeze.json"
    freeze = load(freeze_path) if freeze_path.exists() else freeze_predictions(cohort, bindings)
    if freeze["bindings"] != bindings or freeze["inputs"] != cohort["files"]:
        raise ValueError("Prediction freeze does not match current bindings")
    for name, expected in freeze["files"].items():
        check(WORK / name, expected)
    check(MODEL / "operations.zip", bindings["weights"])
    check(EVIDENCE / "fit.json", bindings["fit"])
    scores, counts = score(freeze)
    panels = load(WORK / "panels.json")
    ledger = load(WORK / "ledger.json")
    if panels != panels_for(ledger):
        raise ValueError("Panels differ from frozen order or actual optical disagreements")
    indices = {q["case"]: i for i, q in enumerate(ledger)}
    panel_counts = {}
    for key in ("unselected", "disagreement"):
        rows = [indices[c] for c in panels[key]]
        panel_counts[key] = {
            a: dict(
                total=len(rows),
                two_sentences=sum(ledger[i]["arms"][a]["sentences"] == 2 for i in rows),
                exact=sum(scores[i]["arms"][a]["exact"] for i in rows),
            )
            for a in ARMS
        }
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        write_json(tmp / "exact.json", scores)
        files = {
            **cohort["files"],
            **freeze["files"],
            "prediction_freeze.json": file_hash(freeze_path),
            "exact.json": file_hash(tmp / "exact.json"),
        }
        result = dict(
            schema=1,
            bindings=bindings,
            files=files,
            outputs=freeze["outputs"],
            native_pngs=cohort["selected"] + freeze["outputs"],
            **counts,
            panels=panels,
            panel_counts=panel_counts,
            review_cases=freeze["review_cases"],
            review_choices=freeze["review_choices"],
            comma_control="Nearest interior comma balances word counts, ties left; replace with period,"
            " capitalize an initial lowercase ASCII letter, otherwise keep following ink."
            " Copy when there is no interior comma.",
            readback="One white 32-pixel row between sentence groups, 80-cell wrap per sentence."
            " Each opaque choice maps to an ordered JSON array of whole sentence strings.",
            exact_basis="Both ordered groups of complete word-image bytes equal both reference groups.",
        )
        publish(tmp, ["exact.json"], result, "emissions.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate"])
    args = parser.parse_args()
    with exclusive():
        if args.command == "prepare":
            r = prepare()
            print(
                json.dumps({k: r[k] for k in ("selected", "tune_rows", "tune_distinct", "classification")})
            )
        else:
            r = evaluate()
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "outputs",
                            "arms",
                            "general_supported",
                            "general_unsupported",
                            "review_cases",
                            "review_choices",
                        )
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
