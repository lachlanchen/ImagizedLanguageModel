"""E32 (references/emotion_image_protocol.md): valence read from meaning images.

Writes references/evidence/e32_emotion_image/result.json and a picture of the valence image.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence/e32_emotion_image"
GOOD = "好喜樂愛美善福吉榮勝優佳歡慶幸甜暖安康健富貴祥順興旺笑慈惠恩"
BAD = "壞悲惡恨醜兇禍凶辱敗劣差哀喪災苦寒危病弱貧賤殃逆衰亡哭殘害怨"
SEEDS, BOOT, SEED = 10, 2000, 20261130


def auc(pos, neg):
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    z = np.load(ROOT / "references/evidence/e25_meaning_in_shape/meaning_images.npz")
    omega = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
    row = {omega[c]: k for k, c in enumerate(z["chars"])}
    img = z["images"].astype(np.float32)
    unit = img / np.maximum(np.linalg.norm(img, axis=1, keepdims=True), 1e-9)
    rng = np.random.default_rng(SEED)

    def run(U):
        g, b = [c for c in GOOD if c in row], [c for c in BAD if c in row]
        gs, bs = [c for c in GOOD[:SEEDS] if c in row], [c for c in BAD[:SEEDS] if c in row]
        gh, bh = [c for c in GOOD[SEEDS:] if c in row], [c for c in BAD[SEEDS:] if c in row]
        v = U[[row[c] for c in gs]].mean(0) - U[[row[c] for c in bs]].mean(0)
        sg, sb = U[[row[c] for c in gh]] @ v, U[[row[c] for c in bh]] @ v
        boots = [auc(sg[rng.integers(0, len(sg), len(sg))], sb[rng.integers(0, len(sb), len(sb))]) for _ in range(BOOT)]
        return dict(auc=auc(sg, sb), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), good_seeds=len(gs), bad_seeds=len(bs),
                    good_held_out=len(gh), bad_held_out=len(bh), dropped="".join(c for c in GOOD + BAD if c not in row)), v, dict(zip(gh, sg.tolist())), dict(zip(bh, sb.tolist()))

    real, v, sg, sb = run(unit)
    shuffled, _, _, _ = run(unit[rng.permutation(len(unit))])
    res = dict(protocol="references/emotion_image_protocol.md", valence=real, shuffled_images=shuffled,
               held_out_scores=dict(good={k: round(x, 4) for k, x in sorted(sg.items(), key=lambda kv: -kv[1])},
                                    bad={k: round(x, 4) for k, x in sorted(sb.items(), key=lambda kv: -kv[1])}),
               decision_valence_readable=bool(real["lo"] > 0.5))
    # which characters lie furthest along the valence image, among all with a meaning image
    s = unit @ v
    order = np.argsort(-s)
    chars = [omega[c] for c in z["chars"]]
    res["most_good_like"] = "".join(chars[i] for i in order[:20])
    res["most_bad_like"] = "".join(chars[i] for i in order[::-1][:20])
    EVID.mkdir(parents=True, exist_ok=True)
    t = np.clip(v[z["layout"]].reshape(32, 32) / (np.abs(v).max() + 1e-9), -1, 1)[..., None]
    red, blue, white = np.array([176, 58, 46], np.float32), np.array([31, 78, 121], np.float32), np.array([255, 255, 255], np.float32)
    rgb = np.where(t > 0, white + (blue - white) * t, white + (red - white) * (-t)).astype(np.uint8)
    Image.fromarray(rgb).resize((256, 256), Image.NEAREST).save(EVID / "valence_image.png")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v2 for k, v2 in res.items() if k != "held_out_scores"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
