"""E30 (references/font_independent_layer_protocol.md): a layer that turns any form
of a character into its canonical sign, trained on seven faces and tested on four
it never saw; the frozen count system reads its output.

Stages (each kept on disk; the machine restarts hourly): render, train, evaluate.
Writes references/evidence/e30_font_independent_layer/result.json and
models/e30_font_layer/encoder.safetensors.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed, shift, to_x  # noqa: E402

Z, FONTS = ROOT / "data/zh_glyph", ROOT / "data/fonts"
EVID, MODEL = ROOT / "references/evidence/e30_font_independent_layer", ROOT / "models/e30_font_layer"
NOTO = "/usr/share/fonts/opentype/noto/"
FACES = {  # name: (file, face index, role)
    "Noto Sans Regular": (NOTO + "NotoSansCJK-Regular.ttc", 2, "train"),
    "Noto Sans Bold": (NOTO + "NotoSansCJK-Bold.ttc", 2, "train"),
    "LXGW WenKai": (str(FONTS / "LXGWWenKaiTC-Regular.ttf"), 0, "train"),
    "ZCOOL XiaoWei": (str(FONTS / "ZCOOLXiaoWei-Regular.ttf"), 0, "train"),
    "ZCOOL KuaiLe": (str(FONTS / "ZCOOLKuaiLe-Regular.ttf"), 0, "train"),
    "Ma Shan Zheng": (str(FONTS / "MaShanZheng-Regular.ttf"), 0, "train"),
    "Long Cang": (str(FONTS / "LongCang-Regular.ttf"), 0, "train"),
    "Noto Serif Regular": (NOTO + "NotoSerifCJK-Regular.ttc", 2, "held-out print"),
    "ZCOOL QingKe HuangYou": (str(FONTS / "ZCOOLQingKeHuangYou-Regular.ttf"), 0, "held-out display"),
    "Zhi Mang Xing": (str(FONTS / "ZhiMangXing-Regular.ttf"), 0, "held-out cursive"),
    "Liu Jian Mao Cao": (str(FONTS / "LiuJianMaoCao-Regular.ttf"), 0, "held-out cursive"),
}
SEED, STEPS, BATCH, LR, WARMUP, TAU, SAVE = 20261130, 4000, 256, 1e-3, 200, 0.07, 250
BARS = {"held-out print": 0.10, "held-out cursive": 0.50}


def render_faces(omega, canonical):
    """cells[name] (n_omega, 32, 32) with the canonical cell where the face lacks the character; has[name]."""
    kept = FONTS / "e30_cells.npz"
    if kept.exists():
        z = np.load(kept)
        return {n: z[f"c{i}"] for i, n in enumerate(FACES)}, {n: z[f"h{i}"] for i, n in enumerate(FACES)}
    from fontTools.ttLib import TTFont

    cells, has = {}, {}
    for name, (path, index, _) in FACES.items():
        cmap = TTFont(path, fontNumber=index, lazy=True).getBestCmap()
        font = ImageFont.truetype(path, 28, index=index)
        out = canonical.copy()
        ok = np.zeros(len(omega), bool)
        for i, c in enumerate(omega):
            if len(c) != 1 or not c.strip() or ord(c) not in cmap or c == "￼":
                continue
            im = Image.new("L", (32, 32), 0)
            d = ImageDraw.Draw(im)
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            d.text(((32 - (r - l)) / 2 - l, (32 - (b - t)) / 2 - t), c, font=font, fill=255)
            a = np.asarray(im)
            if a.max() > 0:
                out[i], ok[i] = a, True
        cells[name], has[name] = out, ok
    np.savez_compressed(kept, **{f"c{i}": cells[n] for i, n in enumerate(FACES)}, **{f"h{i}": has[n] for i, n in enumerate(FACES)})
    return cells, has


def augment(x, rng):
    """Shift up to 2 pixels, scale 0.85 to 1.1, thicken or thin strokes by one pixel."""
    x = shift(x, rng)
    out = torch.zeros_like(x)
    for i in range(len(x)):
        s = int(round(32 * rng.uniform(0.85, 1.1)))
        y = F.interpolate(x[i : i + 1], size=(s, s), mode="bilinear", align_corners=False)
        if s >= 32:
            o = (s - 32) // 2
            out[i] = y[0, :, o : o + 32, o : o + 32]
        else:
            o = (32 - s) // 2
            out[i, :, o : o + s, o : o + s] = y[0]
    k = rng.integers(0, 4, len(x))
    thick = F.max_pool2d(out, 3, 1, 1)
    thin = -F.max_pool2d(-out, 3, 1, 1)
    sel = torch.from_numpy(k)
    out = torch.where((sel == 1)[:, None, None, None], thick, out)
    return torch.where((sel == 2)[:, None, None, None], thin, out)


def train(cells, has, canonical):
    MODEL.mkdir(parents=True, exist_ok=True)
    final = MODEL / "encoder.safetensors"
    from safetensors.torch import load_file, save_file

    torch.manual_seed(SEED)
    enc = EraEncoder()
    if final.exists():
        enc.load_state_dict(load_file(final))
        return enc.eval(), json.loads((MODEL / "fit.json").read_text())
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
    faces = [n for n, v in FACES.items() if v[2] == "train"]
    pools = [np.flatnonzero(has[n]) for n in faces]
    ck, start, log, cpu, wall = FONTS / "e30_ckpt.pt", 0, [], 0.0, 0.0
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        enc.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])
        rng.bit_generator.state = s["numpy_rng"]
        start, log, cpu, wall = s["step"], s["log"], s["cpu"], s["wall"]
        print(json.dumps({"resumed_at": start}), flush=True)
    c0, t0 = time.process_time(), time.time()
    for step in range(start + 1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        f = rng.integers(0, len(faces), BATCH)
        idx = np.array([rng.choice(pools[k]) for k in f])
        img = np.stack([cells[faces[k]][c] for k, c in zip(f, idx)])
        uniq, inv = np.unique(idx, return_inverse=True)
        zh = enc(augment(to_x(img), rng))
        zm = enc(to_x(canonical[uniq]))
        logits = zh @ zm.T / TAU
        inv_t = torch.from_numpy(inv)
        pos = torch.zeros_like(logits, dtype=torch.bool)
        pos[torch.arange(len(inv_t)), inv_t] = True
        back = -(torch.logsumexp(logits.masked_fill(~pos, -torch.inf), 0) - torch.logsumexp(logits, 0)).mean()
        loss = 0.5 * (F.cross_entropy(logits, inv_t) + back)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append(dict(step=step, loss=round(loss.item(), 4)))
            print(json.dumps(log[-1]), flush=True)
        if step % SAVE == 0:
            cpu, wall = cpu + time.process_time() - c0, wall + time.time() - t0
            torch.save(dict(model=enc.state_dict(), opt=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                            step=step, log=log, cpu=cpu, wall=wall), str(ck) + ".tmp")
            Path(str(ck) + ".tmp").replace(ck)
            c0, t0 = time.process_time(), time.time()
    fit = dict(updates=STEPS, batch=BATCH, training_images=int(sum(len(p) for p in pools)), train_cpu_seconds=round(cpu, 1),
               train_wall_seconds=round(wall, 1), log=log)
    save_file({k: v.contiguous() for k, v in enc.state_dict().items()}, final)
    (MODEL / "fit.json").write_text(json.dumps(fit, indent=1) + "\n")
    return enc.eval(), fit


def recognise(enc, images, gallery, chunk=2048):
    out = np.zeros(len(images), np.int64)
    for a in range(0, len(images), chunk):
        out[a : a + chunk] = (embed(enc, images[a : a + chunk]) @ gallery.T).argmax(1).numpy()
    return out


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    cells, has = render_faces(omega, canonical)
    enc, fit = train(cells, has, canonical)
    torch.manual_seed(SEED + 1)
    untrained = EraEncoder().eval()
    train_stream, test, dev = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y = test[1:]
    truth = np.arange(n)
    res = dict(protocol="references/font_independent_layer_protocol.md", fit={k: v for k, v in fit.items() if k != "log"}, faces={},
               coverage={name: int(has[name].sum()) for name in FACES})
    partial = EVID / "partial.json"
    if partial.exists():  # a restart during evaluation: keep the faces already scored
        res["faces"] = json.loads(partial.read_text())["faces"]
    readers = {"raw_pixels": None, "untrained": untrained, "layer": enc}
    gallery = {k: embed(e, canonical) for k, e in readers.items()}
    for name, (_, _, role) in FACES.items():
        if not role.startswith("held-out") or name in res["faces"]:
            continue
        row = dict(role=role, characters=int(has[name].sum()), share_of_test_tokens_in_face=float(has[name][y].mean()))
        for k, e in readers.items():
            rec = recognise(e, cells[name], gallery[k])
            hist = rec[test]
            bits = e14.apply(canon.features(mem, hist, test), par, n)
            row[k] = dict(characters_recognised=float((rec[has[name]] == truth[has[name]]).mean()), tokens_recognised=float((hist[1:] == y).mean()),
                          bits=float(bits.mean()), minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
            if k == "layer":
                layer_rec = rec
        bar = BARS.get(role)
        row["bar_bits"] = bar
        row["within_bar"] = None if bar is None else bool(row["layer"]["minus_canonical"]["mean"] <= bar)
        if bar is not None and not row["within_bar"]:
            # the layer's evidence combined with context, for the characters of the test and development text
            types = np.unique(np.r_[test, dev[: e19.DEV_WINDOWS * e19.CTX + 1]])
            C = (embed(enc, cells[name][types]) @ gallery["layer"].T).numpy()
            row_of = -np.ones(n, np.int64)
            row_of[types] = np.arange(len(types))
            best = None
            for beta in e19.BETAS:
                h, _, _ = e19.read(base, dev, layer_rec, C, row_of, beta, windows=e19.DEV_WINDOWS)
                m = e19.DEV_WINDOWS * e19.CTX
                acc = float((h[1 : m + 1] == dev[1 : m + 1]).mean())
                best = (acc, beta) if best is None or acc > best[0] else best
            h, passes, moved = e19.read(base, test, layer_rec, C, row_of, best[1])
            bits = e14.apply(canon.features(mem, h, test), par, n)
            row["layer_with_context"] = dict(beta=best[1], passes=passes, tokens_recognised=float((h[1:] == y).mean()), bits=float(bits.mean()),
                                             minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
        res["faces"][name] = row
        print(name, json.dumps({k: (v if not isinstance(v, dict) else {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "minus_canonical"} | {"above": round(v["minus_canonical"]["mean"], 3)}) for k, v in row.items()}), flush=True)
        partial.write_text(json.dumps(res, indent=1) + "\n")
    F_ = res["faces"]
    res["decisions"] = dict(
        font_independent_for_print=bool(F_["Noto Serif Regular"]["within_bar"]),
        extends_to_handwriting_styles=bool(all(v["within_bar"] for v in F_.values() if v["role"] == "held-out cursive")))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
