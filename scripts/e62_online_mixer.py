"""E62 (references/online_mixer_protocol.md): one online unit that learns when to trust the memory against the
network. The network and memory are E60's; the test text is characters 65,536 to 262,144 of the Chinese development
text. Step 1 scores the text per token (as `dev_online_mixer.py cache`); step 2 runs the joins.
Writes references/evidence/e62_online_mixer/result.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import dev_online_mixer as mixer  # noqa: E402  (its command line is not run on import: guarded below)

EVID = ROOT / "references/evidence/e62_online_mixer"
NAME, A, B, WINDOW, SEED, DRAWS, STEP = "dev_e62", 65536, 262144, 512, 62, 2000, 0.02


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    cached = mixer.OUT / f"tokens_{NAME}.npz"
    if not cached.exists():
        mixer.cache(NAME, "dev", A, B)
    z = np.load(cached)
    pn, pm, cell, chars = z["pn"], z["pm"], z["cell"], float(z["chars"])
    e60 = json.loads((ROOT / "references/evidence/e60_network_plus_memory/result.json").read_text())
    one = e60["one_share"]
    P = dict(network=pn, memory=pm, one_share=one * pm + (1 - one) * pn, following_share=mixer.following(pn, pm), unit=mixer.unit(pn, pm, cell, STEP),
             unit_cells_only=mixer.unit(pn, pm, cell, STEP, averages=False), unit_averages_only=mixer.unit(pn, pm, cell, STEP, cells=False), better_of_the_two=np.maximum(pn, pm))
    Bt = {k: -np.log2(v) for k, v in P.items()}
    bpc = {k: float(v.sum() / chars) for k, v in Bt.items()}
    page = np.arange(len(pn)) // WINDOW
    pages = int(page.max()) + 1
    per = {k: np.bincount(page, weights=v, minlength=pages) for k, v in Bt.items()}
    pick = np.random.default_rng(SEED).integers(0, pages, size=(DRAWS, pages))

    def interval(a, b):
        d = per[a] - per[b]
        stat = d[pick].sum(1) / chars
        return dict(mean=float(d.sum() / chars), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))

    D = dict(unit_minus_one_share=interval("unit", "one_share"), unit_minus_following=interval("unit", "following_share"), unit_minus_cells_only=interval("unit", "unit_cells_only"),
             unit_minus_averages_only=interval("unit", "unit_averages_only"))
    pred = dict(beats_a_fixed_share=bool(D["unit_minus_one_share"]["mean"] <= -0.04 and D["unit_minus_one_share"]["hi"] < 0), beats_the_following_share=bool(D["unit_minus_following"]["hi"] < 0),
                both_kinds_of_evidence_count=bool(bpc["unit"] < bpc["unit_cells_only"] and bpc["unit"] < bpc["unit_averages_only"]), headroom_remains=bool(bpc["unit"] - bpc["better_of_the_two"] >= 0.4))
    res = dict(protocol="references/online_mixer_protocol.md", test=dict(characters=int(round(chars)), tokens=int(len(pn)), windows=pages), step=STEP, one_share=one, bits_per_character=bpc, differences=D, predictions=pred,
               decisions=dict(a_unit_that_learns_while_it_reads_is_the_better_join=bool(pred["beats_a_fixed_share"] and pred["beats_the_following_share"])))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
