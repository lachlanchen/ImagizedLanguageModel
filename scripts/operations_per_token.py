"""Arithmetic per token: the view mixer against a transformer of MiniMind's shape. Counted from the learner's actual
configuration (its views and the questions on each token's path, weighted by how often each token occurs in the stream),
an operation being one multiply-add, comparison, table read or hash step, and from the network's parameters (6 N
operations a token to train: forward and backward, plus attention). Writes
references/evidence/minimind_baseline/operations_per_token.json. An upper count for the learner, a lower one for the network.
    python3 scripts/operations_per_token.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

OUT = ROOT / "references/evidence/minimind_baseline/operations_per_token.json"


def learner(table, tree, counts, extra_inputs=0, bag=0, field=None):
    V = len(table["chain"])
    NI = V + 3 + extra_inputs + (1 if field else 0)
    p = counts / counts.sum()
    questions = float((p * tree["length"]).sum())  # questions on a token's path, on average
    ctx = float(((table["offs"] > 0).sum(1) + (table["auxc"] != 0).sum(1) + 1).sum()) * 4  # hashing every view's context once a token
    per_q = V * (6 + 5 + 8) + 6 * NI + 30 + bag * (6 + 5 + 8)  # per view: hash, read and unit, update; three joining units and their steps; join, refinement
    if field:  # the field: its readouts (shared and by kind) read, step, and pass back what they wanted; once a token it decays, is normalised, and the last K vectors step
        scales, dims, readouts, K = field
        w = scales * dims
        per_q += readouts * w * (2 + (1 if K else 0))
        ctx += w + 2 * w + (3 * w + K * (w + scales) if K else 0)
    return dict(views=V, inputs=NI, questions_per_token=questions, operations_per_token=questions * per_q + ctx)


def main():
    M, E = ROOT / "data/minimind", ROOT / "data/e65"
    first = np.load(M / "train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=6400)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, 6400))
    S = e64.CHINESE
    base = learner(mixer.views(**S["views"]), tree, counts)
    import e70_best_learner_at_scale as e70

    best = learner(mixer.views(**S["views"], opening=e70.OPENING), tree, counts, extra_inputs=4, bag=16)
    with_field = learner(mixer.views(**S["views"], opening=e70.OPENING), tree, counts, extra_inputs=4, bag=16, field=(4, 128, 2, 16))  # E70 with the field of E72 and the vectors learned of E73
    with_wide_field = learner(mixer.views(**S["views"], opening=e70.OPENING), tree, counts, extra_inputs=4, bag=16, field=(4, 256, 2, 16))  # and the vectors twice as wide (E75): E74's learner
    cfg = json.loads((M / "MiniMind2-Small/config.json").read_text())
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM

    net = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small")
    N = sum(p.numel() for p in net.parameters())
    L, d, seq = cfg.get("num_hidden_layers", 8), cfg.get("hidden_size", 512), 512
    attention = 6 * L * seq * d  # the attention scores and their use, forward and backward, a token (half a window on average, times two)
    train = 6 * N + attention
    res = dict(note="one operation: a multiply-add, comparison, table read or hash step; the learner's count is generous, the network's leaves out normalisation, softmax and the optimizer",
               learner_e65=base, learner_e70=best, learner_e70_with_learned_field=with_field, learner_e74=with_wide_field, network=dict(parameters=int(N), layers=L, width=d, window=seq, operations_per_token_to_train=float(train), operations_per_token_to_read=float(2 * N + attention / 3)),
               ratio_to_train=dict(e65=float(train / base["operations_per_token"]), e70=float(train / best["operations_per_token"]), e70_with_learned_field=float(train / with_field["operations_per_token"]), e74=float(train / with_wide_field["operations_per_token"])),
               measured=dict(learner_cpu_seconds_per_token_one_core=json.loads((E / "token_finished.json").read_text())["cpu_seconds"] / json.loads((E / "tokens.json").read_text())["tokens"]))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
