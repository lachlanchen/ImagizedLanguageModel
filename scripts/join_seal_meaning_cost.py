"""Join original Shuowen answers, gallery availability, CPU clocks and two masked readings."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.measure_seal_lexical_serving import (
    BASE, COST_PIN, DIRECTORY, NATIVE, NATIVE_PIN, QWEN, QWEN_PIN,
    checked, check_file, encode, original_cases, rows, sha,
)


def run():
    assessment = BASE / "seal_gloss_meaning_assessment"
    serving = BASE / "seal_lexical_serving"
    dest = BASE / "seal_meaning_cost"
    if dest.exists():
        raise FileExistsError(dest)
    pins = {
        assessment / "result.json": "3f206a0bc4200f7c1a6bb34268b5acc7f2534e3ab567138a6c9a64a72c053038",
        assessment / "recount.json": "531b3d8ffd5bb90e4dd0aa43c43e105489d51e9d1bd441c665fb8d9ac9ebf2a7",
        serving / "result.json": "6237206b202457a1c6750dcd8150b17f7afd058d49c1ae80f4e6e491d621a504",
        BASE / "seal_gloss_cost/result.json": COST_PIN,
    }
    for path, pin in pins.items():
        check_file(path, pin)
    report = json.loads((assessment / "result.json").read_bytes())
    timing = json.loads((serving / "result.json").read_bytes())
    check_file(serving / "parity.jsonl.gz", timing["parity_sha256"])
    check_file(assessment / "judgments.jsonl.gz", report["files"]["judgments.jsonl.gz"])
    frozen = checked(NATIVE, NATIVE_PIN)
    checked(QWEN, QWEN_PIN)
    check_file(DIRECTORY / "dictionary.json.gz", frozen["bindings"]["models/seal_gloss_reader/dictionary.json.gz"])
    with gzip.open(DIRECTORY / "dictionary.json.gz", "rt") as stream:
        dictionary = json.load(stream)
    from ilm.seal_gloss import canonical

    by_head = defaultdict(list)
    for stored in dictionary["rows"]:
        by_head[stored["head"]].append(stored)
    _, panel = original_cases()
    if timing["panel"] != [meta for meta, _, _ in panel]:
        raise ValueError("Benchmark and original study differ in request order")
    wire = {r["id"]: r for r in json.loads((QWEN / "responses.json").read_bytes())["cases"]}
    http = {r["id"]: r["http_seconds"] for r in json.loads((QWEN / "cost.json").read_bytes())["cases"]}
    votes = defaultdict(dict)
    for row in rows(assessment / "judgments.jsonl.gz"):
        key = (row["reviewer"], row["arm"])
        if key in votes[row["id"]]:
            raise ValueError("Duplicate ballot/arm/case")
        votes[row["id"]][key] = row
    ledger = []
    for meta, raw, native in panel:
        record = votes[meta["id"]]
        if len(record) != 8 or not all(r["source"] == meta["source"] for r in record.values()):
            raise ValueError("Incomplete or mismatched original ballots")
        gold = record["primary", "open_learned"]
        key = sha256(canonical(raw).tobytes()).hexdigest()
        available = [r for r in by_head[gold["head"]] if r["canonical_sha256"] != key]
        grades = {}
        for reviewer in ("primary", "secondary"):
            learned, large = record[reviewer, "open_learned"], record[reviewer, "qwen"]
            if learned["answer"] != native["gloss"] or large["answer"] != wire[meta["id"]]["text"]:
                raise ValueError("Graded text differs from that method's original answer")
            grades[reviewer] = {method: record[reviewer, method]["stopped_whole"]
                                for method in ("open_learned", "open_optical", "closed_learned", "qwen")}
        ledger.append({**meta, "head": gold["head"], "available_open": bool(available),
                       "available_closed": any(r["closed"] for r in available),
                       "retrieved_head": native["head"], "retrieved_xu_id": native["xu_id"],
                       "native_head_correct": native["head"] == gold["head"], "grades": grades,
                       "http_seconds": http[meta["id"]]})
    summary = {}
    for split in ("dev", "test", "pooled"):
        cohort = [r for r in ledger if split == "pooled" or r["split"] == split]
        summary[split] = {}
        for reviewer in ("primary", "secondary"):
            counts = Counter()
            for r in cohort:
                g = r["grades"][reviewer]
                counts["requests"] += 1
                counts["head_available"] += r["available_open"]
                counts["training_head_available"] += r["available_closed"]
                counts["whole_with_gallery_head"] += g["open_learned"] and r["available_open"]
                counts["whole_without_gallery_head"] += g["open_learned"] and not r["available_open"]
                counts["whole_via_same_head"] += g["open_learned"] and r["native_head_correct"]
                counts["native_only"] += g["open_learned"] and not g["qwen"]
                counts["qwen_only"] += g["qwen"] and not g["open_learned"]
                counts["both"] += g["qwen"] and g["open_learned"]
                counts["neither"] += not (g["qwen"] or g["open_learned"])
            summary[split][reviewer] = counts
    http_after = sum(r["http_seconds"] for r in ledger[1:])
    lexical_after = timing["median_seconds"]["lexical"]["after_first_seconds"]
    if abs(http_after - timing["historical_times"]["after_first"]["http"]) > 1e-10:
        raise ValueError("Historical subset costs differ")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        path = stage / "cases.jsonl.gz"
        path.write_bytes(gzip.compress(b"".join(map(encode, ledger)), mtime=0))
        result = {"bindings": {str(p.relative_to(BASE.parent.parent)): v for p, v in pins.items()},
                  "rows_sha256": sha(path), "totals": summary,
                  "scope": "47 warm native calls versus 47 historical local 8B HTTP requests after first",
                  "qwen_http_seconds": http_after, "native_seconds": lexical_after,
                  "http_over_native_elapsed": http_after / lexical_after}
        (stage / "result.json").write_bytes(encode(result))
        stage.rename(dest)
    print(sha(dest / "result.json"))


if __name__ == "__main__":
    run()
