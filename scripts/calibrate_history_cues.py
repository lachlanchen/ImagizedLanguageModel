"""Select high-fidelity familiar question images using only frozen-writer replies to training pages."""

from hashlib import sha256
import numpy as np
import torch
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.train_page_inventory import (
    OUT,
    MODEL,
    KEYS,
    pixels,
    rows,
    values,
    sha,
    write_json,
)
from scripts.train_sourced_history import target
from scripts.evaluate_page_inventory import infer
from scripts.write_pictured_origin_prose import load


def main():
    dest = OUT / "calibration.json"
    if dest.exists():
        raise FileExistsError(dest)
    train = sorted(
        [r for r in rows("train") if len(r["forms"]) == 3 and r["gloss"]],
        key=lambda r: sha256(
            ("cue-calibration|" + r["family"] + r["entry"]).encode()
        ).digest(),
    )
    pages = []
    seen = set()
    for r in train:
        if r["family"] not in seen:
            pages.append(r)
            seen.add(r["family"])
            if len(pages) == 8:
                break
    assert len(pages) == 8
    torch.set_num_threads(1)
    bank_path = MODEL / "pictured_cues.npz"
    bank = PicturedCues(bank_path)
    requests = [x for g in range(12) for x in bank.exemplars(g)]
    group = np.array([g for g in range(12) for _ in bank.exemplars(g)])
    result = {}
    for arm in ("matched", "inventory"):
        weights = MODEL / (arm + ".safetensors")
        net = load(weights)
        correct = np.zeros((len(pages), 7, len(requests)), dtype=bool)
        for i, r in enumerate(pages):
            val = values(r)
            for m in range(1, 8):
                full = m + 8 * ((i + m) % 2)
                order = sorted(
                    [k for k in range(4) if full >> k & 1],
                    key=lambda k: sha256(f'{r["head"]}|key|{k}'.encode()).digest(),
                )
                expected = []
                for g in range(12):
                    chunks = target(g // 6, g % 6, full)
                    expected.append(
                        b"".join(
                            (val[p] if isinstance(p, int) else pixels(p)).tobytes()
                            for p in chunks
                        )
                    )
                outputs = infer(
                    net,
                    requests,
                    [pixels(KEYS[k]) for k in order],
                    [val[k] for k in order],
                    False,
                )
                for j, (y, actions) in enumerate(outputs):
                    correct[i, m - 1, j] = (
                        actions[-1] == 0 and y.tobytes() == expected[group[j]]
                    )
        selections = []
        counts = []
        for g in range(12):
            scores = correct[:, :, group == g].sum(0)
            winner = max(
                range(scores.shape[1]),
                key=lambda j: (scores[:, j].min(), scores[:, j].sum(), -j),
            )
            selections.append(winner)
            counts.append(
                {
                    "first_exact": int(scores[:, 0].sum()),
                    "selected_exact": int(scores[:, winner].sum()),
                    "min_across_masks": int(scores[:, winner].min()),
                }
            )
        np.savez_compressed(
            OUT / (arm + "-calibration.npz"), correct=correct, groups=group
        )
        binding = {
            "indices": selections,
            "weights": sha(weights),
            "bank": sha(bank_path),
        }
        write_json(MODEL / (arm + "-cues.json"), binding)
        result[arm] = dict(
            binding=binding,
            training_outcomes=counts,
            score_file=sha(OUT / (arm + "-calibration.npz")),
        )
    write_json(
        dest,
        dict(
            arms=result,
            families=[r["family"] for r in pages],
            entries=[r["entry"] for r in pages],
            pages=56,
            requests=len(requests),
        ),
    )
    print(
        [
            (a, [c["selected_exact"] for c in v["training_outcomes"]])
            for a, v in result.items()
        ]
    )


if __name__ == "__main__":
    main()
