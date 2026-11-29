"""E12d (references/ilm_multiform_protocol.md): arm GM, the glyph model trained
with each character's image drawn per update from three forms (Noto Sans CJK SC
Regular, Noto Sans CJK SC Bold, WenQuanYi Zen Hei), then scored with the
original face and with Noto Serif CJK SC, a style never seen in training.
A character a training font lacks falls back to the original face in that bank.
Writes references/evidence/e12_zh/multiform.json and models/e4_zh/GM/.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from e12_forms_and_structure import SERIF, render, serif_index  # noqa: E402
from prepare_zh_glyph import CELL  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402
from train_zh_glyph import BATCH, CTX, LR, SEED, STEPS, THREADS, WARMUP, build, evaluate, load, summarize  # noqa: E402

EVID = ROOT / "references/evidence/e12_zh"
MODELS = ROOT / "models/e4_zh/GM"
FORMS = [("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "Noto Sans CJK SC"),
         ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "WenQuanYi Zen Hei")]


def face(path, name):
    for i in range(10):
        f = ImageFont.truetype(path, 28, index=i)
        if f.getname()[0] == name:
            return f
    raise SystemExit(f"{name} not found in {path}")


def missing_image(font):
    im = Image.new("L", (CELL, CELL), 0)
    d = ImageDraw.Draw(im)
    l, t, r, b = d.textbbox((0, 0), "\U0010FFFD", font=font)
    d.text(((CELL - (r - l)) / 2 - l, (CELL - (b - t)) / 2 - t), "\U0010FFFD", font=font, fill=255)
    return np.asarray(im)


def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / "multiform.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    omega = meta["omega"]
    banks, fallback = [d["glyphs"]], {}
    for path, name in FORMS:
        f = face(path, name)
        imgs = render(omega, f)
        miss = np.array([np.array_equal(x, missing_image(f)) for x in imgs])
        imgs[miss] = d["glyphs"][miss]
        fallback[name] = int(miss.sum())
        banks.append(imgs)
    banks = torch.from_numpy(np.stack(banks)).float().div(255).unsqueeze(2)  # (3, |Omega|, 1, 32, 32)
    serif = torch.from_numpy(render(omega, ImageFont.truetype(str(SERIF), 28, index=serif_index()))).float().div(255).unsqueeze(1)
    model, row = build("G", meta, d)
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    order = np.random.default_rng(SEED).permutation(n_win)
    pick = np.random.default_rng(SEED + 1)
    ar = torch.arange(len(omega))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        model.lex.img = banks[torch.from_numpy(pick.integers(0, len(banks), len(omega))), ar]
        idx = order[(step - 1) * BATCH : step * BATCH]
        w = torch.stack([train[k * CTX : k * CTX + CTX + 1] for k in idx])
        logits = model(row[w[:, :-1]])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), row[w[:, 1:]].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            log.append(dict(step=step, loss_bits=loss.item() / np.log(2), seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    train_seconds = time.time() - t0
    model.lex.img = banks[0]
    bits_face, rb_face = evaluate(model, row, d, "G")
    model.lex.img = serif
    bits_serif, rb_serif = evaluate(model, row, d, "G")
    g_face = np.load(ROOT / "references/evidence/e4_zh/G_final_targets.npz")["bits"].astype(np.float64)
    y = d["test"][1:]
    art = d["test_article"][1:]
    cnt = d["counts"][y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    np.savez_compressed(EVID / "multiform_final_targets.npz", face=bits_face.astype(np.float32), serif=bits_serif.astype(np.float32))
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    model.lex.img = banks[0]
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("img", "causal"))},
              MODELS / "weights.safetensors")
    g_serif = json.loads((EVID / "forms_structure.json").read_text())["forms"]["G"]["serif"]["all"]
    res = dict(protocol="references/ilm_multiform_protocol.md", train_seconds=round(train_seconds, 1), fallback=fallback,
               face=summarize(bits_face, rb_face, d), serif=summarize(bits_serif, rb_serif, d),
               serif_minus_face={k: boot(bits_serif - bits_face, art, m) for k, m in masks.items()},
               gm_minus_g_face={k: boot(bits_face - g_face, art, m) for k, m in masks.items()},
               g_reference=dict(face=float(g_face.mean()), serif=g_serif, gap=g_serif - float(g_face.mean())), log=log)
    gap = res["serif_minus_face"]["all"]
    res["invariance_learned"] = bool(gap["mean"] < 0.5 and gap["hi"] < res["g_reference"]["gap"])
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "face", "serif")}, indent=1))


if __name__ == "__main__":
    main()
