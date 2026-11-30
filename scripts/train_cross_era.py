"""E17 (references/cross_era_protocol.md): one sign across eras.

Two shared encoders are trained, each on one half of the characters, to bring
every historical image close to the modern cell of its character. Each is
tested only on the other half: matching held-out historical images to modern
cells, and reading the Chinese test text re-rendered in seal or clerical
script through the frozen E14 count system.
Writes references/evidence/e17_cross_era/result.json and models/e17_cross_era/.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402

DATA = ROOT / "data/evobc"
EVID = ROOT / "references/evidence/e17_cross_era"
MODELS = ROOT / "models/e17_cross_era"
SEED, STEPS, BATCH, LR, WARMUP, TAU, THREADS = 20261129, 3000, 256, 1e-3, 200, 0.07, 2


class EraEncoder(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU())
        self.lin = nn.Linear(128 * 16, d)

    def forward(self, x):
        return F.normalize(self.lin(self.net(x).flatten(1)), dim=-1)


def to_x(cells):
    return torch.from_numpy(cells).float().div(255).unsqueeze(1)


@torch.no_grad()
def embed(enc, cells):
    if enc is None:  # raw pixels
        z = to_x(cells).flatten(1)
        return F.normalize(z, dim=-1)
    return torch.cat([enc(to_x(cells[i : i + 2048])) for i in range(0, len(cells), 2048)])


def shift(x, rng):
    out = torch.zeros_like(x)
    for i in range(len(x)):
        dy, dx = rng.integers(-2, 3, 2)
        ys, yd = (slice(dy, 32), slice(0, 32 - dy)) if dy >= 0 else (slice(0, 32 + dy), slice(-dy, 32))
        xs, xd = (slice(dx, 32), slice(0, 32 - dx)) if dx >= 0 else (slice(0, 32 + dx), slice(-dx, 32))
        out[i, 0, yd, xd] = x[i, 0, ys, xs]
    return out


def train(half, D):
    torch.manual_seed(SEED + half)
    rng = np.random.default_rng(SEED + half)
    enc = EraEncoder()
    pool = np.flatnonzero((D["fold"][D["char"]] == half) & D["ok"][D["char"]] & D["nonempty"])
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
    log, t0, c0 = [], time.time(), time.process_time()
    for step in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        idx = rng.choice(pool, BATCH, replace=False)
        uniq, inv = np.unique(D["char"][idx], return_inverse=True)
        zh = enc(shift(to_x(D["cells"][idx]), rng))
        zm = enc(to_x(D["modern"][uniq]))
        logits = zh @ zm.T / TAU
        inv_t = torch.from_numpy(inv)
        forward = F.cross_entropy(logits, inv_t)
        pos = torch.zeros_like(logits, dtype=torch.bool)
        pos[torch.arange(len(inv_t)), inv_t] = True
        back = -(torch.logsumexp(logits.masked_fill(~pos, -torch.inf), 0) - torch.logsumexp(logits, 0)).mean()
        loss = 0.5 * (forward + back)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append(dict(step=step, loss=round(loss.item(), 4)))
            print(json.dumps(dict(half=half, **log[-1], seconds=round(time.time() - t0, 1))), flush=True)
    enc.eval()
    return enc, dict(train_images=int(len(pool)), train_wall_seconds=round(time.time() - t0, 1),
                     train_cpu_seconds=round(time.process_time() - c0, 1), log=log)


def topk(zq, zg, target, chunk=4096):
    """Rank of the true gallery item for every query, in chunks of queries so the
    similarity matrix never exceeds chunk x gallery (the unchunked form was killed
    by the kernel for memory after both encoders had been trained)."""
    rank = torch.empty(len(zq), dtype=torch.long)
    for a in range(0, len(zq), chunk):
        sim = zq[a : a + chunk] @ zg.T
        true = sim[torch.arange(len(sim)), target[a : a + chunk]]
        rank[a : a + chunk] = (sim > true[:, None]).sum(1)
    return (rank == 0).numpy(), (rank < 10).numpy()


def recovered_fit(half, D):
    """The fit record of an encoder whose training finished before the process was
    killed: the weights were already on disk and the loss log is in the kept log."""
    killed = DATA / "train_killed_exit137.log"
    rows = [json.loads(line) for line in killed.read_text().splitlines() if line.startswith("{")]
    rows = [r for r in rows if r.get("half") == half]
    pool = np.flatnonzero((D["fold"][D["char"]] == half) & D["ok"][D["char"]] & D["nonempty"])
    return dict(train_images=int(len(pool)), train_wall_seconds=rows[-1]["seconds"], train_cpu_seconds=None,
                log=[dict(step=r["step"], loss=r["loss"]) for r in rows],
                note="trained in the run killed during evaluation (exit 137); weights reloaded from disk, CPU seconds not recorded")


def main():
    torch.set_num_threads(THREADS)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    D = dict(cells=np.load(DATA / "cells.npy"), char=np.load(DATA / "char.npy").astype(np.int64), era=np.load(DATA / "era.npy"),
             modern=np.load(DATA / "modern.npy"), ok=np.load(DATA / "modern_ok.npy"), fold=np.load(DATA / "fold.npy"))
    D["nonempty"] = D["cells"].reshape(len(D["cells"]), -1).max(1) > 0
    chars = json.loads((DATA / "chars.json").read_text())
    Z = ROOT / "data/zh_glyph"
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    oidx = {c: i for i, c in enumerate(omega)}
    face = np.load(Z / "glyphs.npy")
    in_omega = np.array([oidx.get(c, -1) for c in chars])
    torch.manual_seed(SEED)
    untrained = EraEncoder().eval()
    trained, fits = {}, {}
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import load_file, save_file
    for half in (0, 1):
        saved = MODELS / f"trained_on_half{half}.safetensors"
        if saved.exists():
            trained[half] = EraEncoder().eval()
            trained[half].load_state_dict(load_file(saved))
            fits[half] = recovered_fit(half, D)
            continue
        trained[half], fits[half] = train(half, D)
        save_file({k: v.contiguous() for k, v in trained[half].state_dict().items()}, saved)
    res = dict(protocol="references/cross_era_protocol.md", fits={str(k): v for k, v in fits.items()}, held_out={}, open_set={}, reading={})
    # ---- endpoints 1 and 2: held-out characters, per era
    per = {name: {e: dict(top1=[], top10=[], o1=[], o10=[], chars=[], ochars=[]) for e in range(6)} for name in ("raw_pixels", "untrained", "learned")}
    gallery_sizes = {}
    for test_half in (0, 1):
        held = np.flatnonzero((D["fold"] == test_half) & D["ok"])
        pos_in_gallery = -np.ones(len(chars), np.int64)
        pos_in_gallery[held] = np.arange(len(held))
        gallery_sizes[str(test_half)] = int(len(held))
        q = np.flatnonzero((D["fold"][D["char"]] == test_half) & D["ok"][D["char"]] & D["nonempty"])
        for name, enc in (("raw_pixels", None), ("untrained", untrained), ("learned", trained[1 - test_half])):
            zq = embed(enc, D["cells"][q])
            t1, t10 = topk(zq, embed(enc, D["modern"][held]), torch.from_numpy(pos_in_gallery[D["char"][q]]))
            qo = in_omega[D["char"][q]] >= 0
            o1, o10 = topk(zq[torch.from_numpy(qo)], embed(enc, face), torch.from_numpy(in_omega[D["char"][q][qo]]))
            for e in range(6):
                m = D["era"][q] == e
                per[name][e]["top1"].append(t1[m]); per[name][e]["top10"].append(t10[m]); per[name][e]["chars"].append(D["char"][q][m])
                mo = D["era"][q][qo] == e
                per[name][e]["o1"].append(o1[mo]); per[name][e]["o10"].append(o10[mo]); per[name][e]["ochars"].append(D["char"][q][qo][mo])
    for e in range(6):
        row, orow = {}, {}
        for name in per:
            p = {k: np.concatenate(v) for k, v in per[name][e].items()}
            row[name] = dict(top1=boot(p["top1"].astype(float), p["chars"], np.ones(len(p["top1"]), bool)), top10=float(p["top10"].mean()), images=int(len(p["top1"])))
            orow[name] = dict(top1=float(p["o1"].mean()), top10=float(p["o10"].mean()), images=int(len(p["o1"])))
        pl, pr = (np.concatenate(per[n][e]["top1"]).astype(float) for n in ("learned", "raw_pixels"))
        row["learned_minus_raw_top1"] = boot(pl - pr, np.concatenate(per["learned"][e]["chars"]), np.ones(len(pl), bool))
        row["ratio_learned_to_raw"] = float(pl.mean() / max(pr.mean(), 1e-9))
        res["held_out"][ERAS[e]] = row
        res["open_set"][ERAS[e]] = orow
    res["gallery_sizes"] = gallery_sizes
    res["chance_top1"] = {k: 1.0 / v for k, v in gallery_sizes.items()}
    # ---- endpoints 3 and 4: reading the test text in seal and clerical script
    train_stream, test = np.load(Z / "train.npy"), np.load(Z / "test.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream.astype(np.int64) + 2], len(omega) + 2).modified_kn(prune_orders=())
    modern_bits = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    gal = {name: embed(enc, face) for name, enc in (("raw_pixels", None), ("learned0", trained[0]), ("learned1", trained[1]))}
    for era in (2, 5):
        first = {}
        for i in np.flatnonzero((D["era"] == era) & D["nonempty"]):
            c = int(D["char"][i])
            if c not in first and in_omega[c] >= 0 and D["ok"][c]:
                first[c] = i
        cs = np.array(sorted(first))
        img = D["cells"][[first[c] for c in cs]]
        tgt = in_omega[cs]
        row = dict(characters_rerendered=int(len(cs)))
        covered = np.zeros(len(omega), bool)
        covered[tgt] = True
        row["share_of_test_tokens_rerendered"] = float(covered[test[:-1]].mean())
        for name in ("raw_pixels", "learned"):
            rec = np.arange(len(omega))
            if name == "raw_pixels":
                rec[tgt] = (embed(None, img) @ gal["raw_pixels"].T).argmax(1).numpy()
            else:  # each character is recognised by the encoder trained on the other half
                for half in (0, 1):
                    m = D["fold"][cs] == half
                    rec[tgt[m]] = (embed(trained[1 - half], img[m]) @ gal[f"learned{1 - half}"].T).argmax(1).numpy()
            hist = rec[test]
            bits = e14.apply(canon.features(mem, hist, test), par, len(omega))
            tok = covered[test[:-1]]
            row[name] = dict(recognition_types=float((rec[tgt] == tgt).mean()), recognition_test_tokens=float((hist[:-1][tok] == test[:-1][tok]).mean()),
                             bits=float(bits.mean()), minus_modern=boot(bits - modern_bits[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
        row["modern_page_bits"] = float(modern_bits.mean())
        res["reading"][ERAS[era]] = row
    seal, cler = res["held_out"]["seal"], res["held_out"]["clerical"]
    res["decisions"] = dict(
        change_of_form_is_learnable=bool(seal["ratio_learned_to_raw"] >= 2 and cler["ratio_learned_to_raw"] >= 2),
        modern_memory_reads_seal_page=bool(res["reading"]["seal"]["learned"]["minus_modern"]["mean"] < 1.0))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "fits"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
