"""Recount the saved TRAIN teacher comparisons from individual vectors and source addresses."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from scripts.etym import bilingual_sentence_supervision as corpus
from scripts.etym import bilingual_visual_pairs as api


def cosine(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def main():
    out = corpus.OUT
    teacher = json.loads((out / "teacher.json").read_bytes())
    for name, expected in teacher["files"].items():
        corpus.require(
            corpus.data.native.hashfile(out / name) == expected,
            "Saved teacher data changed",
        )
    spec = json.loads((out / "probes.json").read_bytes())
    stored = json.loads((out / "teacher_rows.json").read_bytes())
    vectors = np.load(out / "teacher_vectors.npy", allow_pickle=False).tolist()
    lookup = {}
    for key, v in zip(stored["ordered_string_sha256"], vectors, strict=True):
        norm = math.sqrt(cosine(v, v))
        lookup[key] = [a / norm for a in v]

    def vector(text):
        return lookup[sha256(text.encode()).hexdigest()]

    ids = {i for rows in spec["general"].values() for i in rows} | {
        i for case in spec["same_head"] for i in case["ids"]
    }
    palette = corpus.native_palette()[1]
    selected = {}
    row_counts = {}
    replays = 0
    for stratum in ("tatoeba_kaikki", "paws_machine"):
        counts = Counter()
        mass = defaultdict(float)
        for row in api.train(stratum):
            counts[row.source] += 1
            mass[row.zh] += row.weight
            if row.id in ids:
                selected[row.id] = row.provenance
                for seq in (row.zh, row.en):
                    image = corpus.data.strip(seq, palette)
                    corpus.require(
                        corpus.data.read_strip(image) == seq,
                        "Native input round trip failed",
                    )
                    replays += 1
        corpus.require(
            all(abs(total - 1) < 1e-12 for total in mass.values()),
            "Alternative-translation weights differ",
        )
        row_counts[stratum] = dict(counts)
    corpus.require(set(selected) == ids, "Missing probe row")
    by_domain = {}
    domains = spec["general"]
    for source, group in domains.items():
        X = [vector(selected[i].zh) for i in group]
        Y = [vector(selected[i].en) for i in group]
        vals = {}
        for tag, left, right in (("zh_en", X, Y), ("en_zh", Y, X)):
            scores = [[cosine(x, y) for y in right] for x in left]
            diag = [scores[i][i] for i in range(32)]
            ranks = [
                1 + sum(s >= diag[i] for j, s in enumerate(row) if i != j)
                for i, row in enumerate(scores)
            ]
            mean_delta = (
                math.fsum(diag[i] - scores[i][(i + 1) % 32] for i in range(32)) / 32
            )
            target = teacher["general"][source][tag]
            vals[tag] = ranks.count(1)
            corpus.require(
                vals[tag] == target["strict_correct"]
                and abs(mean_delta - target["mean_margin"]) < 2e-12
                and abs(math.fsum(1 / r for r in ranks) / 32 - target["mrr"]) < 2e-12,
                "General recount differs",
            )
        by_domain[source] = vals
    totals = defaultdict(Counter)
    max_diff = 0
    for case, record in zip(spec["same_head"], stored["same_head"], strict=True):
        corpus.require(case["ids"] == record["ids"], "Wrong sense row address")
        pp = [selected[i] for i in case["ids"]]
        corpus.require(
            pp[0].family == pp[1].family and pp[0].head == pp[1].head,
            "Invalid same-head pair",
        )
        for name in ("zh_gloss", "en_gloss", "zh_en", "gloss_zh"):
            a, b = name.split("_")
            scores = [
                [cosine(vector(getattr(p, a)), vector(getattr(q, b))) for q in pp]
                for p in pp
            ]
            max_diff = max(
                max_diff,
                *[
                    abs(scores[i][j] - record["scores"][name][i][j])
                    for i in (0, 1)
                    for j in (0, 1)
                ],
            )
            deltas = [scores[i][i] - scores[i][1 - i] for i in (0, 1)]
            both = sum(d > 0 for d in deltas)
            totals[name].update(
                strict_correct=both,
                both_correct=int(both == 2),
                neither_correct=int(both == 0),
                correct_assignment=int(sum(deltas) > 0),
                usage_ties=deltas.count(0),
            )
    for name, counts in totals.items():
        corpus.require(
            all(teacher["same_head"][name][k] == v for k, v in counts.items()),
            "Same-head recount differs",
        )
    corpus.require(max_diff < 2e-12, "Saved same-head cosine differs")
    rc = dict(
        training_rows=row_counts,
        native_strips_replayed=replays,
        independent_general=by_domain,
        same_head=totals,
        largest_absolute_cosine_difference=max_diff,
        verified_weight_sum_per_chinese_image=True,
        parent_teacher_sha256=corpus.data.native.hashfile(out / "teacher.json"),
        recount_sha256=corpus.data.native.hashfile(Path(__file__)),
    )
    corpus.dump(out / "recount.json", rc)
    print(json.dumps(rc))


if __name__ == "__main__":
    main()
