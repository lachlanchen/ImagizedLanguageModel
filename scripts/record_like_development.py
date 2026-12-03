"""Bring the development record of the blurred views (references/evidence/like_contexts/development.json) up to date
from the logs of scripts/dev_like_contexts.py (data/dev/like) and scripts/dev_like_shape.py (data/dev/like_shape).
An arm already in the record is kept as it stands; an arm whose per-token bits are on disk gets its difference in each
million tokens. Nothing here is a registered test.

    python3 scripts/record_like_development.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/like_contexts/development.json"
LIKE, SHAPE = ROOT / "data/dev/like", ROOT / "data/dev/like_shape"


def main():
    rec = json.loads(OUT.read_text())
    have = {a["arm"] for a in rec["arms"]}
    last = {}
    for line in (LIKE / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        last[(r["arm"], r["tokens"])] = r
    for (arm, tokens), r in sorted(last.items()):
        if tokens != (1 << 22 if arm.startswith("f_") else 1 << 23):
            continue
        log2 = int(np.log2(tokens))
        got, base = LIKE / f"{arm}_{log2}.npy", (ROOT / "data/e78/tok_svec_reset.npy") if arm.startswith("f_") else LIKE / f"base_{log2}.npy"
        if arm in have:
            continue  # kept as it stands
        r["by_block"] = None
        if got.exists() and base.exists() and "minus_base_second_half" in r:
            d = np.load(got).astype(np.float64) - np.asarray(np.load(base, mmap_mode="r")[:tokens], np.float64)
            r["by_block"] = [round(float(x), 4) for x in d.reshape(-1, 1 << 20).mean(1)]
        rec["arms"].append(r)
    rec["arms"].sort(key=lambda a: a["arm"])
    rec["controls"] = ("kexact: the sixteen views with every code the sign itself (sixteen more tables of the two exact contexts, each hashed its own way); "
                       "krandom, krandom1: codes cut from vectors drawn at random (random partitions of the signs); kconst: every sign the same code (sixteen more tables of the two shorter contexts); "
                       "kwide, ktwo: codes from wider company vectors and from company two places each side; klearned: codes from the vectors E74 learned over the whole stream (looks ahead: a bound); "
                       "big: no new view, every table twice the size (the sixteen views add half as many cells again); big3: twice the size for the tables of the last two and of the last three signs only; "
                       "bigk: every table twice the size and the sixteen views of k23mix.")
    if (SHAPE / "log.jsonl").exists():
        rows = {}
        for line in (SHAPE / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[r["arm"]] = r
        rec["chinese_characters"] = dict(
            what="scripts/dev_like_shape.py: Chinese Wikipedia as in E64 (2^23 training characters, the learner of counted views, tables of 2^22 cells), bits per character on the validation split "
                 "(data/zh_glyph/dev.npy) while learning, after one pass over the training text; minus_base is arm minus base with its 95% interval. The test split is not read.",
            arms=[rows[a] for a in ("base", "company", "shape", "random", "company16", "both", "parts", "company_parts") if a in rows])
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(len(rec["arms"]), "arms;", [a["arm"] for a in rec.get("chinese_characters", {}).get("arms", [])])


if __name__ == "__main__":
    main()
