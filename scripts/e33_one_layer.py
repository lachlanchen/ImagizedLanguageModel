"""E33 (references/one_layer_protocol.md): one layer for print, real handwriting and
historic forms. The E30 layer is trained on with handwritten and historic images
added; every form is then read with the layer's candidates and the reader's context.

Stages (each kept on disk; the machine restarts hourly): split, train, score form by form.
Writes references/evidence/e33_one_layer/result.json and models/e33_one_layer/encoder.safetensors.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed, to_x  # noqa: E402

Z, HAND, EVO = ROOT / "data/zh_glyph", ROOT / "data/hand", ROOT / "data/evobc"
EVID, MODEL, CACHE = ROOT / "references/evidence/e33_one_layer", ROOT / "models/e33_one_layer", ROOT / "data/e33"
SEED, STEPS, MIX, LR, WARMUP, TAU, SAVE = 20261133, 4000, (96, 80, 80), 1e-3, 200, 0.07, 250
K, PASSES, DEV_WINDOWS, CTX = 16, 2, 128, e14.CTX
BARS = {"held-out print": 0.10, "handwriting": 0.50, "historic": 1.0}
TRAIN, DEV, TEST = 0, 1, 2


def split_group(n, rng):
    """Roles of the n distinct cells of one character in one stage."""
    role = np.full(n, TRAIN, np.int8)
    if n >= 3:
        perm = rng.permutation(n)
        role[perm[0]] = DEV
        role[perm[1 : 1 + max(1, int(round(0.2 * n)))]] = TEST
    elif n == 2:
        role[rng.permutation(2)[1]] = TEST
    return role


def historic(omega):
    """EVOBC cells of characters in the inventory, pixel-identical cells of one
    character and stage merged, each with its role."""
    kept = CACHE / "historic.npz"
    if kept.exists():
        z = np.load(kept)
        return z["cells"], z["label"], z["era"], z["role"]
    cells, char, era = np.load(EVO / "cells.npy"), np.load(EVO / "char.npy").astype(np.int64), np.load(EVO / "era.npy")
    ok = np.load(EVO / "modern_ok.npy")
    chars = json.loads((EVO / "chars.json").read_text())
    oidx = {c: i for i, c in enumerate(omega)}
    in_omega = np.array([oidx.get(c, -1) for c in chars])
    use = np.flatnonzero((cells.reshape(len(cells), -1).max(1) > 0) & (in_omega[char] >= 0) & ok[char])
    label = in_omega[char[use]]
    order = use[np.lexsort((use, label, era[use]))]
    rng = np.random.default_rng(SEED)
    keep, roles = [], []
    key = era[order].astype(np.int64) * len(omega) + in_omega[char[order]]
    cut = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        seen, group = set(), []
        for i in order[a:b]:
            h = hashlib.blake2b(cells[i].tobytes(), digest_size=12).digest()
            if h not in seen:
                seen.add(h)
                group.append(i)
        keep += group
        roles.append(split_group(len(group), rng))
    keep = np.array(keep)
    out = cells[keep], in_omega[char[keep]].astype(np.int32), era[keep].astype(np.int8), np.concatenate(roles)
    np.savez_compressed(kept, cells=out[0], label=out[1], era=out[2], role=out[3])
    return out


def handwriting():
    cells, label, sample = np.load(HAND / "cells.npy"), np.load(HAND / "char.npy"), np.load(HAND / "sample.npy")
    use = cells.reshape(len(cells), -1).max(1) > 0
    cells, label, sample = cells[use], label[use], sample[use]
    role = np.where(sample <= 39, TRAIN, np.where(sample <= 43, DEV, TEST)).astype(np.int8)
    return cells, label.astype(np.int32), role


class Pool:
    """Images grouped by a key, for drawing a key uniformly and then one of its images."""

    def __init__(self, key, index):
        order = np.argsort(key, kind="stable")
        self.flat = index[order]
        self.keys, self.start, self.count = np.unique(key[order], return_index=True, return_counts=True)

    def draw(self, rng, n):
        g = rng.integers(0, len(self.keys), n)
        return self.flat[self.start[g] + (rng.random(n) * self.count[g]).astype(np.int64)]


def train(cells, has, canonical, hand, hist):
    MODEL.mkdir(parents=True, exist_ok=True)
    final = MODEL / "encoder.safetensors"
    from safetensors.torch import load_file, save_file

    enc = EraEncoder()
    if final.exists():
        enc.load_state_dict(load_file(final))
        return enc.eval(), json.loads((MODEL / "fit.json").read_text())
    enc.load_state_dict(load_file(e30.MODEL / "encoder.safetensors"))  # the one change starts from the E30 layer
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
    faces = [n for n, v in e30.FACES.items() if v[2] == "train"]
    pools = [np.flatnonzero(has[n]) for n in faces]
    hc, hl, hr = hand
    tc, tl, te, tr = hist
    hi, ti = np.flatnonzero(hr == TRAIN), np.flatnonzero(tr == TRAIN)
    hand_pool = Pool(hl[hi].astype(np.int64), hi)
    hist_pool = Pool(te[ti].astype(np.int64) * len(canonical) + tl[ti], ti)
    ck, start, log, cpu, wall = CACHE / "ckpt.pt", 0, [], 0.0, 0.0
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
        f = rng.integers(0, len(faces), MIX[0])
        ip = np.array([rng.choice(pools[k]) for k in f])
        ih, it = hand_pool.draw(rng, MIX[1]), hist_pool.draw(rng, MIX[2])
        img = np.concatenate([np.stack([cells[faces[k]][c] for k, c in zip(f, ip)]), hc[ih], tc[it]])
        idx = np.concatenate([ip, hl[ih], tl[it]]).astype(np.int64)
        uniq, inv = np.unique(idx, return_inverse=True)
        zh = enc(e30.augment(to_x(img), rng))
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
    fit = dict(updates=STEPS, batch=list(MIX), started_from="models/e30_font_layer/encoder.safetensors", handwritten_training_images=int(len(hi)),
               historic_training_images=int(len(ti)), printed_training_images=int(sum(len(p) for p in pools)), train_cpu_seconds=round(cpu, 1),
               train_wall_seconds=round(wall, 1), log=log)
    save_file({k: v.contiguous() for k, v in enc.state_dict().items()}, final)
    (MODEL / "fit.json").write_text(json.dumps(fit, indent=1) + "\n")
    return enc.eval(), fit


def candidates(enc, images, gallery, k=K, chunk=2048):
    """The k nearest canonical signs of each image and their similarities, best first."""
    cand, sim = np.zeros((len(images), k), np.int64), np.zeros((len(images), k), np.float32)
    for a in range(0, len(images), chunk):
        S = (embed(enc, images[a : a + chunk]) @ gallery.T).numpy()
        part = np.argpartition(-S, k, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, axis=1)
        cand[a : a + chunk], sim[a : a + chunk] = np.take_along_axis(part, o, 1), np.take_along_axis(ps, o, 1)
    return cand, sim


def lay_out(stream, label, n_omega, seed):
    """For each token of the stream, one of the images of its character (uniformly), or -1."""
    order = np.argsort(label, kind="stable")
    count = np.bincount(label, minlength=n_omega)
    start = np.cumsum(count) - count
    u = np.random.default_rng(seed).random(len(stream))
    c = count[stream]
    return np.where(c > 0, order[np.minimum(start[stream] + (u * c).astype(np.int64), len(order) - 1)], -1)


def read_tokens(base, truth, inst, cand, sim, beta, windows=None):
    """Greedy reading with context. Tokens with inst < 0 are read as themselves."""
    hist = np.where(inst >= 0, cand[np.maximum(inst, 0), 0], truth)
    Wy, Wi = e14.windows(truth), e14.windows(inst)
    if windows:
        Wy, Wi = Wy[:windows], Wi[:windows]
    n = len(Wy)
    for _ in range(PASSES):
        D = e14.windows(hist)[:n].copy()
        for j in range(1, CTX + 1):
            m = np.flatnonzero(Wi[:, j] >= 0)
            D[:, j] = Wy[:, j]
            if len(m):
                P = e19.dense_at(base, D[m], j)
                ii = Wi[m, j]
                score = np.log(np.maximum(P[np.arange(len(m))[:, None], cand[ii]], 1e-30)) + (beta / TAU) * sim[ii]
                D[m, j] = cand[ii, score.argmax(1)]
        new = hist.copy()
        new[1 : 1 + n * CTX] = D[:, 1:].reshape(-1)
        hist = new
    return hist


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import load_file

    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    cells, has = e30.render_faces(omega, canonical)
    hand, hist = handwriting(), historic(omega)
    enc, fit = train(cells, has, canonical, hand, hist)
    before = EraEncoder().eval()
    before.load_state_dict(load_file(e30.MODEL / "encoder.safetensors"))
    readers = {"raw_pixels": None, "e30_layer": before, "layer": enc}
    gallery = {k: embed(e, canonical) for k, e in readers.items()}
    train_stream, test, dev = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    dev = dev[: DEV_WINDOWS * CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y = test[1:]

    hc, hl, hr = hand
    tc, tl, te, tr = hist
    forms = {}  # name: (kind, test images, test labels, development images, development labels)
    for name, (_, _, role) in e30.FACES.items():
        if role.startswith("held-out"):
            ids = np.flatnonzero(has[name])
            forms[name] = (role, cells[name][ids], ids, cells[name][ids], ids)
    forms["handwriting"] = ("handwriting", hc[hr == TEST], hl[hr == TEST].astype(np.int64), hc[hr == DEV], hl[hr == DEV].astype(np.int64))
    for e, era in enumerate(ERAS):
        a, b = (te == e) & (tr == TEST), (te == e) & (tr == DEV)
        forms[era] = ("historic", tc[a], tl[a].astype(np.int64), tc[b], tl[b].astype(np.int64))

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(
        protocol="references/one_layer_protocol.md", fit={k: v for k, v in fit.items() if k != "log"}, candidates=K, passes=PASSES, forms={},
        split=dict(handwriting={k: int((hr == v).sum()) for k, v in (("train", TRAIN), ("development", DEV), ("test", TEST))},
                   historic={era: {k: int(((te == e) & (tr == v)).sum()) for k, v in (("train", TRAIN), ("development", DEV), ("test", TEST))} for e, era in enumerate(ERAS)}))
    for f, (name, (kind, ti, tl_, di, dl_)) in enumerate(forms.items()):
        if name in res["forms"]:
            continue
        t0 = time.time()
        inst = lay_out(test, tl_, n, SEED + 10 * f)
        inst[0] = -1
        shown = inst[1:] >= 0
        row = dict(kind=kind, test_images=int(len(ti)), characters=int(len(np.unique(tl_))), share_of_test_tokens_in_form=float(shown.mean()), readers={})

        def scored(h):
            bits = e14.apply(canon.features(mem, h, test), par, n)
            return dict(tokens_recognised=float((h[1:] == y)[shown].mean()), page_tokens_recognised=float((h[1:] == y).mean()), bits=float(bits.mean()),
                        minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))

        for k, e in readers.items():
            cand, sim = candidates(e, ti, gallery[k])
            h = np.where(inst >= 0, cand[np.maximum(inst, 0), 0], test)
            row["readers"][k] = dict(images_recognised=float((cand[:, 0] == tl_).mean()), **scored(h))
        row["right_sign_among_candidates"] = float((cand == tl_[:, None]).any(1).mean())
        dcand, dsim = candidates(enc, di, gallery["layer"])
        dinst = lay_out(dev, dl_, n, SEED + 10 * f + 1)
        dinst[0] = -1
        dshown = dinst[1:] >= 0
        best = None
        for beta in e19.BETAS:
            h = read_tokens(base, dev, dinst, dcand, dsim, beta)
            acc = float((h[1:] == dev[1:])[dshown].mean()) if dshown.any() else 0.0
            best = (acc, beta) if best is None or acc > best[0] else best
        h = read_tokens(base, test, inst, cand, sim, best[1])
        row["readers"]["layer_with_context"] = dict(beta=best[1], development_tokens_recognised=best[0], **scored(h))
        np.save(EVID / f"read_{name.replace(' ', '_')}.npy", h.astype(np.int32))
        row["bar_bits"] = BARS.get(kind)
        row["within_bar"] = None if row["bar_bits"] is None else bool(row["readers"]["layer_with_context"]["minus_canonical"]["mean"] <= row["bar_bits"])
        row["seconds"] = round(time.time() - t0)
        res["forms"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: ({a: ({x: (round(z, 4) if isinstance(z, float) else z) for x, z in b.items() if x != "minus_canonical"} | {"above": round(b["minus_canonical"]["mean"], 3)}) for a, b in v.items()} if k == "readers" else v) for k, v in row.items()}), flush=True)
    F_ = res["forms"]
    stages = {era: bool(F_[era]["within_bar"]) for era in ERAS}
    res["decisions"] = dict(print_is_kept=bool(F_["Noto Serif Regular"]["within_bar"]), real_handwriting_is_read=bool(F_["handwriting"]["within_bar"]),
                            historic_stages_read=stages, historic_forms_are_read=bool(all(stages.values())))
    res["decisions"]["one_layer_reads_all_three_kinds"] = bool(res["decisions"]["print_is_kept"] and res["decisions"]["real_handwriting_is_read"] and res["decisions"]["historic_forms_are_read"])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
