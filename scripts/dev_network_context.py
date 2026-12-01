"""Development (not a registered test): how far back the network's lead reaches. MiniMind reads tokens of the slice
of its own text given only the last k tokens before each (after a start-of-text token), for k = 1 ... 128, on 12,000
positions drawn at random, and the bits it pays are sorted by how much of the local context the whole text had shown
with the token (the counts of scripts/dev_exact_counts_at_scale.py). Beside it: the token learner of E65 at the same
positions, which had read all the text before the slice and uses the whole passage.
    python3 -W ignore scripts/dev_network_context.py
"""

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M, E = ROOT / "data/minimind", ROOT / "data/e65"
OUT = ROOT / "references/evidence/minimind_baseline/network_by_context_length.json"
KS, N, SEED = (1, 2, 4, 8, 16, 32, 64, 128), 12000, 20261201


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    info = json.loads((E / "tokens.json").read_text())
    a0 = info["slice_start"]
    te = np.asarray(np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")[a0:], np.int64)
    T = len(te)
    bm = np.load(E / "token_bits.npy", mmap_mode="r")[a0:].astype(np.float64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    longest = np.full(T, -1, np.int64)
    for k in range(0, 13):
        c = np.load(ROOT / f"data/dev/exact_counts/order_{k}.npz")["c"]
        longest[c > 0] = k
    pos = np.sort(np.random.default_rng(SEED).choice(np.arange(max(KS), T), N, replace=False))
    bos = tok.bos_token_id
    res = dict(positions=N, seed=SEED, full_context=dict(network=float(bn[pos].mean()), learner=float(bm[pos].mean())), by_context_length={})
    got = {}
    t0 = time.process_time()
    for k in KS:
        out = np.zeros(N)
        with torch.no_grad():
            for b in range(0, N, 256):
                p = pos[b : b + 256]
                x = torch.tensor(np.concatenate([np.full((len(p), 1), bos), np.stack([te[q - k : q] for q in p])], axis=1))
                logp = torch.log_softmax(model(x).logits[:, -1].double(), -1)
                out[b : b + len(p)] = -logp[torch.arange(len(p)), torch.tensor(te[p])].numpy() / math.log(2)
        got[k] = out
        res["by_context_length"][str(k)] = float(out.mean())
        print(json.dumps(dict(k=k, network_bits_per_token=round(float(out.mean()), 4), cpu_seconds=round(time.process_time() - t0))), flush=True)
    groups = (("met after at most 1 token before", longest <= 1), ("after the 2 before", longest == 2), ("after the 3 before", longest == 3), ("after the 4 or 5 before", (longest == 4) | (longest == 5)), ("after 6 or more before", longest >= 6))
    res["rows"] = []
    for name, m in groups:
        mm = m[pos]
        res["rows"].append(dict(kind=name, share_of_tokens=float(mm.mean()), learner=float(bm[pos][mm].mean()), network_full=float(bn[pos][mm].mean()), network_by_context_length={str(k): float(got[k][mm].mean()) for k in KS}))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["full_context"]), json.dumps(res["by_context_length"]))
    for r in res["rows"]:
        print(f"  {r['kind']:34s} {100 * r['share_of_tokens']:5.1f}%  learner {r['learner']:5.2f}  network: full {r['network_full']:5.2f} | " + " ".join(f"{k}:{r['network_by_context_length'][str(k)]:.2f}" for k in KS))


if __name__ == "__main__":
    main()
