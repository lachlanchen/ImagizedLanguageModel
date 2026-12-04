"""Check every within-domain rank by scalar cosine sums on authenticated frozen vectors."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts import reserve_visual_sentence_translation as reserve
from scripts.etym.cache_bilingual_sentence_targets import Targets


def unit(v):
    values = np.asarray(v, dtype=np.float64)
    norm = math.sqrt(math.fsum((values * values).tolist()))
    return values / norm if norm else values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--scores-sha256", required=True)
    args = p.parse_args()
    release = reserve.ROOT / "references/evidence/visual_sentence_translation"
    seal = json.loads(reserve.checked(release / "freeze.json", args.freeze_sha256))
    score = json.loads(reserve.checked(reserve.OUT / "scores.json", args.scores_sha256))
    reserve.require(score["freeze_sha256"] == args.freeze_sha256, "Score freeze mismatch")
    rows = list(
        map(
            json.loads,
            gzip.decompress(
                reserve.checked(reserve.OUT / "scores.jsonl.gz", score["rows_sha256"])
            ).splitlines(),
        )
    )
    cases = json.loads(reserve.checked(release / "emissions.json", seal["files"]["emissions.json"]))[
        "cases"
    ]
    reserve.require(
        len(rows) == 256
        and [(r["domain"], r["id"]) for r in rows] == [(r["domain"], r["id"]) for r in cases],
        "Rank row order",
    )
    reserve.checked(release / "students.npz", seal["files"]["students.npz"])
    from scripts.etym import visual_translation_partition as data

    refs = list(data.references(freeze_path=release / "freeze.json", freeze_sha256=args.freeze_sha256))
    targets = Targets(
        reserve.ROOT / "artifacts/bilingual_sentence_targets", expected_sha256=data.CACHE_SHA
    )
    groups = []
    for row, ref in zip(rows, refs, strict=True):
        reserve.require(
            row["id"] == ref.id
            and tuple(row["original_ids"]) == ref.original_ids
            and tuple(row["teacher_indices"]) == ref.teacher_indices,
            "Changed original target address",
        )
        vectors = []
        for rid, idx in zip(ref.original_ids, ref.teacher_indices, strict=True):
            reserve.require(targets.rows[rid][1] == idx, "Cache address")
            t = unit(targets[rid])
            reserve.require(np.isfinite(t).all() and t.any(), "Invalid teacher vector")
            vectors.append(t)
        groups.append(vectors)
    counters = Counter()
    max_error = 0.0
    with np.load(release / "students.npz", allow_pickle=False) as archive:
        for arm in ("genuine", "permuted"):
            students = archive[arm]
            reserve.require(
                students.dtype == np.float32 and students.shape == (256, 1024), "Invalid student file"
            )
            for i, r in enumerate(rows):
                q = unit(students[i])
                scores = {
                    j: max(math.fsum((q * t).tolist()) for t in group)
                    for j, group in enumerate(groups)
                    if rows[j]["domain"] == r["domain"]
                }
                reserve.require(len(scores) == 128, "Invalid domain")
                own = scores[i]
                rank = 1 + sum(v >= own for j, v in scores.items() if j != i)
                ties = sum(v == own for j, v in scores.items() if j != i)
                original = r["ranks"][arm]
                reserve.require(
                    rank == original["rank"] and ties == original["tied_rivals"],
                    f"Conservative rank differs at {r['id']}/{arm}",
                )
                max_error = max(max_error, abs(own - original["own_cosine"]))
                counters[arm, r["domain"]] += rank == 1
    reserve.require(max_error <= 1e-12, "Own cosine differs")
    output = {
        "freeze_sha256": args.freeze_sha256,
        "scores_sha256": args.scores_sha256,
        "original_reference_groups": len(groups),
        "attached_links": sum(map(len, groups)),
        "verified_ranks": 2 * len(rows),
        "group_comparisons": 2 * len(rows) * 128,
        "max_abs_own_cosine_difference": max_error,
        "verified_strict_top1": {
            arm: {d: counters[arm, d] for d in reserve.DOMAINS} for arm in ("genuine", "permuted")
        },
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    raw = (json.dumps(output, sort_keys=True, indent=2) + "\n").encode()
    path = reserve.OUT / "rank_recount.json"
    if path.exists():
        reserve.require(path.read_bytes() == raw, "Independent rank recount changed")
    else:
        with path.open("xb") as f:
            f.write(raw)


if __name__ == "__main__":
    main()
