"""E35 (references/font_coverage_protocol.md): does the number of training families
buy the reading of faces never seen? Layers trained on 12, 24 and 41 families, as
E30 was on 6, are scored on seven held-out faces.

Stages kept on disk (the machine restarts hourly): render, train each layer, score.
Writes references/evidence/e35_font_coverage/result.json and models/e35_font_coverage/.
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
import e30_font_independent_layer as e30  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed, to_x  # noqa: E402

Z, FONTS = ROOT / "data/zh_glyph", ROOT / "data/fonts"
EVID, MODEL = ROOT / "references/evidence/e35_font_coverage", ROOT / "models/e35_font_coverage"
FAM = json.loads((EVID / "families.json").read_text())
SIZES = {12: 6, 24: 18, 41: 35}  # families in all: new families added to E30's six
CONTEXT_FACES = ("Noto Serif Regular", "Zhi Mang Xing", "Liu Jian Mao Cao")


def render_more(omega, canonical):
    """Cells of the 47 further faces: name -> (n_omega, 32, 32), and which characters each has."""
    kept = FONTS / "e35_cells.npz"
    names = [f for fam in sorted(FAM["families"]) for f in FAM["families"][fam]]
    if kept.exists():
        z = np.load(kept)
        return {n: z[f"c{i}"] for i, n in enumerate(names)}, {n: z[f"h{i}"] for i, n in enumerate(names)}
    from fontTools.ttLib import TTFont

    cells, has = {}, {}
    for name in names:
        path = str(FONTS / "more" / name)
        cmap = TTFont(path, lazy=True).getBestCmap()
        font = ImageFont.truetype(path, 28)
        out, ok = canonical.copy(), np.zeros(len(omega), bool)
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
        print(json.dumps({"rendered": name, "characters": int(ok.sum())}), flush=True)
    np.savez_compressed(kept, **{f"c{i}": cells[n] for i, n in enumerate(names)}, **{f"h{i}": has[n] for i, n in enumerate(names)})
    return cells, has


def train(tag, faces, cells, has, canonical):
    """E30's training, on the given faces."""
    MODEL.mkdir(parents=True, exist_ok=True)
    final = MODEL / f"encoder_{tag}.safetensors"
    from safetensors.torch import load_file, save_file

    torch.manual_seed(e30.SEED)
    enc = EraEncoder()
    if final.exists():
        enc.load_state_dict(load_file(final))
        return enc.eval(), json.loads((MODEL / f"fit_{tag}.json").read_text())
    rng = np.random.default_rng(e30.SEED)
    opt = torch.optim.AdamW(enc.parameters(), lr=e30.LR, weight_decay=0.01)
    pools = [np.flatnonzero(has[n]) for n in faces]
    ck, start, log, cpu, wall = FONTS / f"e35_ckpt_{tag}.pt", 0, [], 0.0, 0.0
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        enc.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])
        rng.bit_generator.state = s["numpy_rng"]
        start, log, cpu, wall = s["step"], s["log"], s["cpu"], s["wall"]
        print(json.dumps({"layer": tag, "resumed_at": start}), flush=True)
    c0, t0 = time.process_time(), time.time()
    for step in range(start + 1, e30.STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = e30.LR * min(1.0, step / e30.WARMUP)
        f = rng.integers(0, len(faces), e30.BATCH)
        idx = np.array([rng.choice(pools[k]) for k in f])
        img = np.stack([cells[faces[k]][c] for k, c in zip(f, idx)])
        uniq, inv = np.unique(idx, return_inverse=True)
        zh = enc(e30.augment(to_x(img), rng))
        zm = enc(to_x(canonical[uniq]))
        logits = zh @ zm.T / e30.TAU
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
            print(json.dumps(dict(layer=tag, **log[-1])), flush=True)
        if step % e30.SAVE == 0:
            cpu, wall = cpu + time.process_time() - c0, wall + time.time() - t0
            torch.save(dict(model=enc.state_dict(), opt=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                            step=step, log=log, cpu=cpu, wall=wall), str(ck) + ".tmp")
            Path(str(ck) + ".tmp").replace(ck)
            c0, t0 = time.process_time(), time.time()
    fit = dict(updates=e30.STEPS, batch=e30.BATCH, faces=len(faces), training_images=int(sum(len(p) for p in pools)), train_cpu_seconds=round(cpu, 1), log=log)
    save_file({k: v.contiguous() for k, v in enc.state_dict().items()}, final)
    (MODEL / f"fit_{tag}.json").write_text(json.dumps(fit, indent=1) + "\n")
    return enc.eval(), fit


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    from safetensors.torch import load_file

    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    cells, has = e30.render_faces(omega, canonical)
    more_cells, more_has = render_more(omega, canonical)
    cells.update(more_cells), has.update(more_has)
    base_faces = [name for name, v in e30.FACES.items() if v[2] == "train"]
    held = [name for name, v in e30.FACES.items() if v[2].startswith("held-out")] + [f for fam in FAM["held_out"] for f in FAM["families"][fam]]
    layers = {}
    first = EraEncoder().eval()
    first.load_state_dict(load_file(e30.MODEL / "encoder.safetensors"))
    layers[6] = (first, dict(faces=len(base_faces)))
    for size, k in SIZES.items():
        faces = base_faces + [f for fam in FAM["order"][:k] for f in FAM["families"][fam]]
        assert not set(faces) & set(held) and "NotoSerifHK[wght].ttf" not in faces
        enc, fit = train(str(size), faces, cells, has, canonical)
        layers[size] = (enc, {a: b for a, b in fit.items() if a != "log"})
    train_stream, test, dev = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y, truth = test[1:], np.arange(n)
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(
        protocol="references/font_coverage_protocol.md", held_out=held, layers={str(s): v[1] for s, v in layers.items()}, scores={}, context={})
    for size, (enc, _) in layers.items():
        gallery = embed(enc, canonical)
        for name in held:
            key = f"{size}|{name}"
            if key in res["scores"]:
                continue
            rec = np.where(has[name], e30.recognise(enc, cells[name], gallery), truth)  # a character the face lacks is read as itself
            hist = rec[test]
            shown = has[name][y]
            bits = e14.apply(canon.features(mem, hist, test), par, n)
            res["scores"][key] = dict(families=size, face=name, characters=int(has[name].sum()), share_of_test_tokens_in_face=float(shown.mean()),
                                      characters_recognised=float((rec[has[name]] == truth[has[name]]).mean()), tokens_recognised=float((hist[1:] == y)[shown].mean()),
                                      bits=float(bits.mean()), minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["scores"][key].items() if k != "minus_canonical"}), flush=True)
    top = max(layers)
    enc = layers[top][0]
    gallery = embed(enc, canonical)
    for name in CONTEXT_FACES:  # as in E30: the layer's evidence combined with context
        if name in res["context"]:
            continue
        layer_rec = e30.recognise(enc, cells[name], gallery)
        types = np.unique(np.r_[test, dev[: e19.DEV_WINDOWS * e19.CTX + 1]])
        C = (embed(enc, cells[name][types]) @ gallery.T).numpy()
        row_of = -np.ones(n, np.int64)
        row_of[types] = np.arange(len(types))
        best = None
        for beta in e19.BETAS:
            h, _, _ = e19.read(base, dev, layer_rec, C, row_of, beta, windows=e19.DEV_WINDOWS)
            m = e19.DEV_WINDOWS * e19.CTX
            acc = float((h[1 : m + 1] == dev[1 : m + 1]).mean())
            best = (acc, beta) if best is None or acc > best[0] else best
        h, passes, _ = e19.read(base, test, layer_rec, C, row_of, best[1])
        bits = e14.apply(canon.features(mem, h, test), par, n)
        res["context"][name] = dict(families=top, beta=best[1], passes=passes, tokens_recognised=float((h[1:] == y).mean()), bits=float(bits.mean()),
                                    minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["context"][name].items() if k != "minus_canonical"}), flush=True)
    S = res["scores"]
    sizes = sorted(layers)
    curve = {name: [S[f"{s}|{name}"]["characters_recognised"] for s in sizes] for name in held}
    hard = ("ZCOOL QingKe HuangYou", "Zhi Mang Xing", "Liu Jian Mao Cao")
    serif = [S[f"{s}|Noto Serif Regular"]["tokens_recognised"] for s in sizes]
    res["curve_characters_recognised"] = dict(families=sizes, faces=curve)
    res["predictions"] = dict(
        rises_at_every_step={name: bool(all(b > a for a, b in zip(curve[name], curve[name][1:]))) for name in hard},
        display_at_least_60=bool(curve[hard[0]][-1] >= 0.60), cursive_mean_at_least_30=bool((curve[hard[1]][-1] + curve[hard[2]][-1]) / 2 >= 0.30),
        serif_within_one_point=bool(abs(serif[-1] - serif[0]) <= 0.01))
    res["decisions"] = dict(more_faces_buy_unseen_styles=bool(all(res["predictions"]["rises_at_every_step"].values())),
                            coverage_reached_for_cursive=bool(all(res["context"][f]["minus_canonical"]["mean"] <= 0.50 for f in CONTEXT_FACES[1:])))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(curve=res["curve_characters_recognised"], predictions=res["predictions"], decisions=res["decisions"])))


if __name__ == "__main__":
    main()
