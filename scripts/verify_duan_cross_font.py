"""Recount the paired Serif results by slicing the released PNGs on their native grid."""

from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

PUBLIC = Path(__file__).resolve().parents[1] / "references/evidence/duan_cross_font"
FREEZE = "5428045e9d6516b54c6af9ade7f22dfda4823344eb82b864f9152879e8dbbaf8"
LEDGER = "bd5be190963a11cbcc644d967f9a18ac58096f799c47e0c0ad7cc0502ba45a2b"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def groups(blob):
    with Image.open(BytesIO(blob)) as image:
        w, h = image.size
        check(image.mode == "L" and w % 32 == h % 32 == 0, "Invalid grid")
        result = [[]]
        for y in range(0, h, 32):
            band = image.crop((0, y, w, y + 32))
            if band.getextrema() == (127, 127):
                result.append([])
                continue
            for x in range(0, w, 32):
                tile = band.crop((x, 0, x + 32, 32))
                if tile.getextrema() != (255, 255):
                    result[-1].append(tile.tobytes())
        check(all(result), "Empty clause")
        return tuple(map(tuple, result))


def run():
    seal = json.loads((PUBLIC / "freeze.json").read_bytes())
    report = json.loads((PUBLIC / "score.json").read_bytes())
    prior = PUBLIC.parent / "duan_commentary/scores.jsonl.gz"
    files = {PUBLIC / k: v for k, v in (seal["files"] | report["files"]).items()}
    for path, digest in (
        files | {PUBLIC / "freeze.json": FREEZE, prior: LEDGER}
    ).items():
        check(sha256(path.read_bytes()).hexdigest() == digest, "Changed " + str(path))
    scores = Counter()
    pair_counts = {k: Counter() for k in report["pairs"]}
    verified = 0
    used = set()
    with ZipFile(PUBLIC / "serif_pixels.zip") as z:

        @lru_cache(maxsize=384)
        def read(key):
            blob = z.read(key + ".png")
            check(sha256(blob).hexdigest() == key, "Invalid PNG digest")
            used.add(key + ".png")
            return groups(blob)

        old = (r for r in records(prior) if r["split"] == "test")
        for e, g, label in zip(
            records(PUBLIC / "emissions.jsonl.gz"),
            old,
            records(PUBLIC / "scores.jsonl.gz"),
            strict=True,
        ):
            check(
                e["id"] == label["id"] == g["id"] and label["target"] == g["target"],
                "Changed reference",
            )
            correct = {"sans": g["correct"]["learned"]}
            clauses = read(e["page"]) if e["page"] else None
            if e["note"]:
                check(len(read(e["note"])) == 1, "Invalid query")
            if clauses:
                check(len(set(clauses)) == len(clauses), "Duplicate Serif candidates")
            for name in ("adapted", "lexical", "raw"):
                a = e["arms"][name]
                if a is None:
                    check(not (e["page"] and e["note"]), "Missing supported answer")
                    correct[name] = False
                else:
                    (reply,) = read(a["png"])
                    check(
                        reply == clauses[a["index"]],
                        "Reply differs from selected source cells",
                    )
                    correct[name] = reply == clauses[g["target"]]
                    verified += 1
            check(correct == label["correct"], "Pixel grade disagrees with index grade")
            scores.update(k for k, v in correct.items() if v)
            for k, table in pair_counts.items():
                a, b = k.split("-")
                table[(correct[a], correct[b])] += 1
        check(
            set(z.namelist()) == used and len(used) == len(z.namelist()),
            "Stray archive members",
        )
    check(dict(scores) == report["correct"], "Marginal totals differ")
    for k, table in pair_counts.items():
        for label, flags in dict(
            both=(1, 1), gains=(1, 0), losses=(0, 1), neither=(0, 0)
        ).items():
            check(report["pairs"][k][label] == table[flags], "Paired counts differ")
    return dict(
        freeze=FREEZE,
        score_sha256=sha256((PUBLIC / "score.json").read_bytes()).hexdigest(),
        unique_pngs=len(used),
        serif_answers_recounted=verified,
        correct=dict(scores),
        paired_tables_verified=len(pair_counts),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
