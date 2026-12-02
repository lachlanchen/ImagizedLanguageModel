"""Check coverage of the prose writer's missing words with a frozen lexical predictor."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import signal
import statistics
import time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.nice(10)

from ilm.visual_lm.ink_spelling import cells
from ilm.visual_lm.word_derivation import DEFAULT, WordDerivation
from scripts.fit_grounded_ink_writer import digest, load_training, ROOT, store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Frozen word-derivation receipt containing the private weights SHA-256",
    )
    args = parser.parse_args()
    out = ROOT / "references/evidence/grounded_ink_writer/derived_word_coverage.json"
    if out.exists():
        raise FileExistsError(out)
    signal.alarm(300)
    start = time.monotonic()
    fit = json.loads(args.fit.read_bytes())
    weights_sha = digest(DEFAULT)
    if weights_sha not in json.dumps(fit):
        raise ValueError("Lexical fit receipt does not bind these weights")
    idx = ROOT / "references/evidence/grounded_ink_writer/spelling_use.json"
    marked = json.loads(idx.read_bytes())["records"]["witnessed"]
    needed = {(r["case"], r["group"], r["word"]) for r in marked}
    assert len(needed) == len(marked) == 322
    model = WordDerivation.load(DEFAULT)
    assert len(model.relations) == 6

    @lru_cache(maxsize=8192)
    def outputs(word):
        atom = cells(word)
        if len(atom) > 32:
            return ()
        return tuple(b"".join(model.predict(atom, key)) for key in model.relations)

    counts = Counter()
    cases = []
    for row in load_training():
        if row["witnesses"] is None:
            continue
        src = set(
            w for w, r in zip(row["src"], row["regions"], strict=True) if r in (1, 2)
        )
        candidates = {p for w in src for p in outputs(w) if p}
        clipped = {w[:-1024] for w in src if len(w) > 1024}
        desired = [
            w
            for g, group in enumerate(row["groups"])
            for i, w in enumerate(group)
            if (row["id"], g, i) in needed
        ]
        if not desired:
            raise ValueError(
                "Expected missing prose words on each reviewed training page"
            )
        hits = sum(w in candidates for w in desired)
        case = dict(
            case=row["id"],
            source_words=len(src),
            inputs_over_32=sum(len(w) > 32 * 1024 for w in src),
            candidates=len(candidates),
            missing=len(desired),
            identity=sum(w in src for w in desired),
            clipped=sum(w in clipped for w in desired),
            learned=hits,
            beyond_clip=sum(w in candidates and w not in clipped for w in desired),
            both_routes=sum(w in candidates or w in clipped for w in desired),
            complete=hits == len(desired),
        )
        cases.append(case)
        counts.update(
            {
                k: case[k]
                for k in (
                    "missing",
                    "identity",
                    "clipped",
                    "learned",
                    "beyond_clip",
                    "both_routes",
                    "complete",
                    "inputs_over_32",
                )
            }
        )
    counts["pages"] = len(cases)
    counts["pages_covered"] = sum(r["learned"] > 0 for r in cases)
    assert (
        counts["missing"] == 322 and counts["pages"] == 46 and counts["identity"] == 0
    )
    study = dict(
        counts=dict(counts),
        candidates_per_page_median=statistics.median(r["candidates"] for r in cases),
        qualified=counts["learned"] >= 32 and counts["pages_covered"] >= 10,
        cases=cases,
        protocol=digest(ROOT / "references/derived_words_in_prose_protocol.md"),
        code=digest(Path(__file__)),
        fit=digest(args.fit),
        weights=weights_sha,
        prose_positions_receipt=digest(idx),
        seconds=time.monotonic() - start,
    )
    store(out, study)
    print(json.dumps({k: v for k, v in study.items() if k != "cases"}))


if __name__ == "__main__":
    main()
