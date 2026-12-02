"""Recount paired interventions with identical neutral scores for identical pictured alternatives."""

import numpy as np
from scripts.evaluate_visual_causal_choice import questions
from scripts.prepare_causal_book_words import PUB, old
from scripts.score_passage_selector import bounds


def main():
    data = questions()
    source = PUB / "copa_scores.npz"
    assert old.base.sha(source) == old.base.read(PUB / "copa.json")["scores"]
    all_results = {}
    with np.load(source) as a:
        for split, rows in data.items():
            y = np.array([r["label"] for r in rows])
            g = np.arange(len(rows)) % 500
            for arm in ("dense", "endpoint"):
                raw = a[f"{split}_{arm}"]
                neutral = raw[:, :, 1].copy()
                scores = {}
                # Match by text and connector, independent of option position and correct label.
                lookup = {}
                for i, row in enumerate(rows):
                    for c, wording in enumerate(row["choices"]):
                        neutral[i, c] = lookup.setdefault(
                            (wording, row["ask"]), neutral[i, c]
                        )
                drift = np.max(np.abs(neutral - raw[:, :, 1]))
                for name, m in [
                    ("conditional", raw[:, :, 0]),
                    ("neutral", neutral),
                    ("calibrated", raw[:, :, 0] - neutral),
                ]:
                    signed = (m[:, 0] - m[:, 1]) * (1 - 2 * y)
                    ok = signed > 1e-4
                    scores[name] = dict(
                        n=len(ok),
                        correct=int(ok.sum()),
                        ties=int((np.abs(signed) <= 1e-4).sum()),
                        ci=bounds(ok, np.zeros(len(ok)), g),
                    )
                    if split == "balanced":
                        change = signed[:500] + signed[500:]
                        scores[name].update(
                            both=int((ok[:500] & ok[500:]).sum()),
                            neither=int((~ok[:500] & ~ok[500:]).sum()),
                            interaction=int((change > 1e-4).sum()),
                            interaction_ties=int((np.abs(change) <= 1e-4).sum()),
                        )
                if split == "balanced":
                    assert (
                        scores["neutral"]["interaction_ties"] == 500
                        and scores["neutral"]["both"] == 0
                    )
                    assert (
                        scores["conditional"]["interaction"]
                        == scores["calibrated"]["interaction"]
                    )
                all_results[f"{split}_{arm}"] = dict(
                    measurements=scores, max_neutral_nats_drift=float(drift)
                )
    old.base.dump(
        PUB / "copa_audit.json",
        dict(source=old.base.sha(source), outcomes=all_results, tolerance=1e-4),
    )
    print(
        {k: v["measurements"]["calibrated"] for k, v in all_results.items()}, flush=True
    )


if __name__ == "__main__":
    main()
