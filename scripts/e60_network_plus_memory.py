"""E60 (references/network_plus_memory_protocol.md): a trained network and a memory written in one pass, on new
material. MiniMind2-Small as released, unchanged; the count system of this project over 2^23 characters of Chinese
Wikipedia in MiniMind's tokens; joined token by token in three ways. Scored on characters 65,536 to 262,144 of the
test text. No training step. Writes references/evidence/e60_network_plus_memory/result.json and windows.npz.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.reader import Reader  # noqa: E402

EVID = ROOT / "references/evidence/e60_network_plus_memory"
M, Z = ROOT / "data/minimind", ROOT / "data/zh_glyph"
N_TRAIN, DEV_CHARS, TEST_FROM, TEST_TO, WINDOW, V = 2 ** 23, 65536, 65536, 262144, 512, 6400
ALPHA, ETA, SEED, DRAWS = 0.1, 0.25, 60, 2000


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *m: print(*m, round(time.time() - t0), "s", flush=True)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    text = lambda name, a, b: "".join(omega[i] for i in np.load(Z / f"{name}.npy")[a:b])
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    ids = lambda s: np.asarray(tok(s, add_special_tokens=False)["input_ids"], np.int64)
    cache = M / f"wiki_train_{N_TRAIN}_tokens.npy"
    if not cache.exists():
        np.save(cache, ids(text("train", 0, N_TRAIN)).astype(np.int32))
    tr = np.load(cache).astype(np.int64)
    dev_text, test_text = text("dev", 0, DEV_CHARS), text("test", TEST_FROM, TEST_TO)
    dv, te = ids(dev_text), ids(test_text)
    cut = int(len(tr) * 0.97)
    c1 = time.process_time()
    memory = Reader.build(tr[:cut], [str(i) for i in range(V)], tr[cut:], copy=True, log=lambda m: None)
    memory_cpu = time.process_time() - c1
    log("memory written; CPU seconds", round(memory_cpu))
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    bos = tok.bos_token_id

    def network(x):
        """The network's probability of every token and its highest probability there, in windows of 512 that start afresh."""
        p, sure = np.zeros(len(x)), np.zeros(len(x))
        with torch.no_grad():
            for s in range(0, len(x), WINDOW):
                piece = x[s : s + WINDOW]
                lp = torch.log_softmax(model(torch.tensor([[bos] + piece.tolist()])).logits[0, : len(piece)].double(), -1)
                p[s : s + len(piece)] = lp[torch.arange(len(piece)), torch.from_numpy(piece)].exp().numpy()
                sure[s : s + len(piece)] = lp.max(1).values.exp().numpy()
        return p, sure

    def remembered(x):
        f = memory._features(x)
        p, k = memory._copy_features(x)
        return 2.0 ** (-memory._bits(f, p, k).reshape(-1)), f["klen"].reshape(-1), k.reshape(-1)  # tokens 1 .. n

    def both(x):
        pn, sure = network(x)
        pm, klen, kind = remembered(x)
        n = len(pm)
        return pn[1 : n + 1], pm, klen[:n] * 100 + kind[:n] * 10 + np.digitize(sure[1 : n + 1], [0.1, 0.3, 0.6, 0.9]), n

    def fit(pm, pn, start=0.5):
        a = start
        for _ in range(100):
            a = float(np.mean(a * pm / (a * pm + (1 - a) * pn)))
        return a

    def following(pn, pm):
        w, p = 0.5, np.empty(len(pn))
        for t in range(len(pn)):
            p[t] = w * pm[t] + (1 - w) * pn[t]
            a, b = w * pm[t] ** ETA, (1 - w) * pn[t] ** ETA
            w = a / (a + b)
            w = (1 - ALPHA) * w + ALPHA * (1 - w)
        return p

    pn_d, pm_d, cell_d, _ = both(dv)
    one = fit(pm_d, pn_d)
    share = {int(c): (fit(pm_d[cell_d == c], pn_d[cell_d == c], one) if (cell_d == c).sum() >= 50 else one) for c in np.unique(cell_d)}
    log("shares fitted on development text; one share", round(one, 3), "cells", len(share))
    c2 = time.process_time()
    pn, pm, cell, n = both(te)
    score_cpu = time.process_time() - c2
    chars = len(test_text) * n / len(te)
    by_cell = np.array([share.get(int(c), one) for c in cell])
    P = dict(network=pn, memory=pm, one_share=one * pm + (1 - one) * pn, shares_by_context=by_cell * pm + (1 - by_cell) * pn, following_share=following(pn, pm), better_of_the_two=np.maximum(pn, pm))
    B = {k: -np.log2(v) for k, v in P.items()}
    bpc = {k: float(v.sum() / chars) for k, v in B.items()}
    page = np.arange(n) // WINDOW
    pages = int(page.max()) + 1
    per = {k: np.bincount(page, weights=v, minlength=pages) for k, v in B.items()}
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, pages, size=(DRAWS, pages))
    cpp = chars / pages  # characters per window, taken as even

    def interval(a, b):
        d = per[a] - per[b]
        stat = d[pick].sum(1) / (cpp * pages)
        return dict(mean=float(d.sum() / chars), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))

    D = dict(one_share_minus_network=interval("one_share", "network"), one_share_minus_memory=interval("one_share", "memory"), context_minus_one_share=interval("shares_by_context", "one_share"),
             following_minus_one_share=interval("following_share", "one_share"))
    best = min(bpc[k] for k in ("one_share", "shares_by_context", "following_share"))
    pred = dict(complementary=bool(D["one_share_minus_network"]["mean"] <= -0.8 and D["one_share_minus_network"]["hi"] < 0 and D["one_share_minus_memory"]["mean"] <= -0.3 and D["one_share_minus_memory"]["hi"] < 0),
                context_helps=bool(D["context_minus_one_share"]["mean"] <= -0.02 and D["context_minus_one_share"]["hi"] < 0),
                following_success_helps=bool(D["following_minus_one_share"]["mean"] <= -0.05 and D["following_minus_one_share"]["hi"] < 0),
                headroom_remains=bool(best - bpc["better_of_the_two"] >= 0.4))
    res = dict(protocol="references/network_plus_memory_protocol.md", network="jingyaogong/MiniMind2-Small, released weights, unchanged", network_parameters=int(sum(p.numel() for p in model.parameters())),
               memory_training_characters=N_TRAIN, memory_tokens=int(cut), memory_cpu_seconds=round(memory_cpu, 1), network_and_memory_scoring_cpu_seconds=round(score_cpu, 1),
               test=dict(characters=int(round(chars)), tokens=int(n), windows=pages, characters_per_token=float(len(test_text) / len(te))), one_share=one, context_cells=len(share), alpha=ALPHA, eta=ETA,
               bits_per_character=bpc, tokens_where_memory_is_better=float((pm > pn).mean()), differences=D, predictions=pred,
               decisions=dict(complementary_on_new_material=pred["complementary"]), seconds=round(time.time() - t0))
    np.savez_compressed(EVID / "windows.npz", **{k: v for k, v in per.items()})
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(bits_per_character=bpc, differences=D, predictions=pred, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    main()
