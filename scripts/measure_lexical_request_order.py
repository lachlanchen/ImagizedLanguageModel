"""Diagnose reciprocity, directional bias and third-field errors on the frozen supplementary requests."""

from collections import Counter
import json
import numpy as np
import torch
from scripts.evaluate_lexical_request import predictors
from scripts.lexical_request_data import PUBLIC, NAMES, RESULT
from scripts.train_dictionary_parts import write_json


def main():
    dest = RESULT / "order_diagnosis.json"
    if dest.exists():
        raise FileExistsError("Frozen scope diagnosis exists")
    groups = json.loads((PUBLIC / "scope_frames.json").read_text())["rows"]
    torch.set_num_threads(2)
    texts = [t for g in groups for p in g["pairs"] for t in (p["a"], p["b"])]
    outcome = {}
    for arm, scores in predictors(texts).items():
        summary = Counter()
        records = []
        for j, g in enumerate(groups):
            a, b = [NAMES.index(k) for k in g["relations"]]
            for i in range(6):
                raw = scores[j * 12 + i * 2 : j * 12 + i * 2 + 2]
                s = np.rint(raw * 1e6).astype(np.int64)
                m, n = int(s[0, a] - s[0, b]), int(s[1, b] - s[1, a])
                interaction = m + n
                bias = m - n
                assert (min(m, n) > 0) == (interaction > abs(bias))
                exact_raw = bool(raw[0, a] > raw[0, b] and raw[1, b] > raw[1, a])
                category = (
                    "no_positive_interaction"
                    if interaction <= 0
                    else "bias_dominates"
                    if interaction <= abs(bias)
                    else "reciprocal"
                )
                summary.update([category])
                summary["rounding_changes"] += int((min(m, n) > 0) != exact_raw)
                full = bool(raw[0].argmax() == a and raw[1].argmax() == b)
                summary["all_fields_both"] += int(full)
                records.append(
                    dict(
                        relations=g["relations"],
                        form=i + 1,
                        interaction=interaction,
                        bias=bias,
                        reciprocal=exact_raw,
                        all_fields_both=full,
                    )
                )
        outcome[arm] = dict(summary=dict(summary), forms=records)
        print(arm, summary)
    write_json(dest, dict(scale=1000000, relation_pairs=30, arms=outcome))


if __name__ == "__main__":
    main()
