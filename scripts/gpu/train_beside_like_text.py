"""E66b, steps 2 to 4: the memory's one pass, then MiniMind's shape trained alone or beside it, scored on like text.

Protocol: references/training_beside_the_mixer_like_text_protocol.md. The data folder is written by
scripts/gpu/prepare_like_text.py. This file is new so that scripts/gpu/train_with_memory.py, which the workstation's
full-corpus run binds, is not changed; the network, optimiser, schedule, batches, loss and checkpoints are that file's.

  --mode memory   the view mixer (settings of scripts/e64_token_join.py) reads the training tokens once, learning.
                  Then it reads the development and the test tokens FROZEN, each straight after the training text
                  (no count, weight or vector changes; the primary score), and then both again LEARNING
                  (development, then test; the secondary score). Writes memory.npz and memory.json into --data.
  --mode plain    the network alone. At every evaluation it is scored alone and joined with the frozen memory
                  (the equal-memory arm), on the development and the test tokens.
  --mode beside   the network trained on the join with the memory (share 0.3), scored in the same way.

What "frozen" leaves: the learner's views still see the held-out text it has read so far in that part, as the
network sees its window of 512 tokens; the learner's window is the part so far (at most 65,536 tokens).

The share of a join is fitted on the development tokens and used unchanged on the test tokens. Every evaluation
appends a line to <out>/log.jsonl and saves the network's probability of every development and test token to
<out>/evals/, so that scripts/e66b_assemble.py can choose checkpoints on development and take differences token by
token on test.

  python3 scripts/gpu/train_beside_like_text.py --mode memory --data runs/e66b_A/data --tokenizer ./tok
  python3 scripts/gpu/train_beside_like_text.py --mode plain  --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/plain
  python3 scripts/gpu/train_beside_like_text.py --mode beside --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/beside

Runs resume from their checkpoint if stopped. The memory's pass is not resumable and is short.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KEPT = ("si", "su", "cur", "curw", "last_member", "mtab", "curp", "mvec", "mstate", "fstate")  # where the learner stands in a text (Mixer.write keeps the same)


def build_mixer(train, vocab, tok, bits):
    """The view mixer exactly as scripts/gpu/train_with_memory.py builds it for E66 (settings e64)."""
    from ilm import mixer

    first = train[: min(len(train), 6477372)]  # the signs' code is built from the first tokens only
    counts = np.bincount(first, minlength=vocab)
    same = [(0, ()), (0, (1,)), (0, (1, 2))]
    table = mixer.views(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=same, stretch=same, opening=())
    line_end = tok("\n", add_special_tokens=False)["input_ids"]
    return mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, vocab)), table, content=mixer.content_signs(counts),
                       page_sign=line_end[0] if len(line_end) == 1 else -1, bits=bits, high=2, match_min=4, stretch_len=4096)


def memory_pass(data, tok, vocab, bits, log):
    train = np.load(data / "train_tokens.npy").astype(np.int64)
    dev = np.load(data / "dev_tokens.npy").astype(np.int64)
    test = np.load(data / "test_tokens.npy").astype(np.int64)
    assert len(dev) == len(test)
    T, D = len(train), len(dev)
    ids = np.concatenate([train, dev, test])
    t0 = time.time()
    m = build_mixer(train, vocab, tok, bits)
    got = np.zeros(T, np.float32)
    step = 1 << 22
    for a in range(0, T, step):
        b = min(a + step, T)
        got[a:b] = m.read(ids, a, b)
        log(f"mixer: {b:,} of {T:,} training tokens read, {float(got[a:b].mean()):.3f} bits per token on the last stretch")
    seconds = time.time() - t0
    keep = {k: getattr(m, k).copy() for k in KEPT}

    def back():
        for k, v in keep.items():
            getattr(m, k)[...] = v

    dev_frozen = m.read(ids, T, T + D, learn=False)
    back()
    again = m.read(ids, T, T + D, learn=False)  # a frozen read leaves nothing behind: the same read gives the same bits
    back()
    repeats = bool(np.array_equal(dev_frozen, again))
    ids[T : T + D], ids[T + D :] = test, dev  # the test tokens straight after the training text
    test_frozen = m.read(ids, T, T + D, learn=False)
    back()
    ids[T : T + D], ids[T + D :] = dev, test
    learning = m.read(ids, T, T + 2 * D)  # and learning: development, then test
    p = lambda bits_: (2.0 ** (-np.asarray(bits_, np.float64))).astype(np.float32)
    np.savez(data / "memory.npz", train=p(got), dev_frozen=p(dev_frozen), test_frozen=p(test_frozen), dev_learning=p(learning[:D]), test_learning=p(learning[D:]))
    man = json.loads((data / "manifest.json").read_text())
    per = lambda bits_, part: float(np.asarray(bits_, np.float64)[1:].mean() * man[f"{part}_tokens"] / man[f"{part}_characters"])
    rec = dict(seconds=round(seconds, 1), mixer_bits=bits, frozen_read_repeats=repeats, training_bits_per_token_last_stretch=float(got[-min(T, step):].mean()),
               bits_per_character=dict(dev_frozen=per(dev_frozen, "dev"), test_frozen=per(test_frozen, "test"), dev_learning=per(learning[:D], "dev"), test_learning=per(learning[D:], "test")))
    (data / "memory.json").write_text(json.dumps(rec, indent=1))
    log(json.dumps(rec))
    if not repeats:
        raise SystemExit("a frozen read changed the learner: do not use this memory")


def fit_share(pm, pn):
    """The memory's share in the join, by the fixed-point of its mean responsibility (as in E66)."""
    w = 0.5
    for _ in range(60):
        w = float(np.mean(w * pm / (w * pm + (1 - w) * pn)))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("memory", "plain", "beside"), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--eval-minutes", type=float, default=5.0)
    ap.add_argument("--share", type=float, default=0.3, help="the memory's share in the joined prediction during training")
    ap.add_argument("--mixer-bits", type=int, default=24)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    data = Path(a.data)
    t_start = time.time()
    log = lambda m: print(f"[{time.time() - t_start:7.0f}s] {m}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    vocab = len(tok)
    man = json.loads((data / "manifest.json").read_text())
    if a.mode == "memory":
        if (data / "memory.json").exists():
            raise SystemExit(f"{data / 'memory.json'} exists: the memory's pass is done")
        memory_pass(data, tok, vocab, a.mixer_bits, log)
        return

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    if not a.out:
        raise SystemExit("--out is needed")
    out = Path(a.out)
    (out / "evals").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    train = np.load(data / "train_tokens.npy").astype(np.int64)
    parts = {k: np.load(data / f"{k}_tokens.npy").astype(np.int64) for k in ("dev", "test")}
    tokens_per_character = {k: man[f"{k}_tokens"] / man[f"{k}_characters"] for k in parts}
    mem = np.load(data / "memory.npz")
    memory_seconds = json.loads((data / "memory.json").read_text())["seconds"]
    pm = {k: np.maximum(mem[k].astype(np.float64)[1:], 1e-12) for k in ("dev_frozen", "test_frozen", "dev_learning", "test_learning")}
    log(f"{len(train):,} training tokens, {len(parts['dev']):,} development and {len(parts['test']):,} test tokens, device {dev_}")

    cfg = LlamaConfig(vocab_size=vocab, hidden_size=a.hidden, intermediate_size=int(a.hidden * 2.75), num_hidden_layers=a.layers, num_attention_heads=a.heads, num_key_value_heads=a.kv_heads,
                      max_position_embeddings=max(a.seq, 1024), rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=tok.bos_token_id or 1, eos_token_id=tok.eos_token_id or 2)
    model = LlamaForCausalLM(cfg).to(dev_)
    log(f"network: {sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ckpt = out / "checkpoint.pt"
    step, trained = 0, 0.0
    sample_state = None
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=dev_, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, trained = ck["step"], ck["trained_seconds"]
        sample_state = ck.get("sample_state")
        log(f"resumed at step {step}, {trained:.0f} s trained")
    budget = a.hours * 3600
    tr = torch.from_numpy(train)
    pmt = torch.from_numpy(mem["train"]) if a.mode == "beside" else None
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev_ == "cuda" else torch.autocast("cpu", enabled=False)

    def network_probabilities(held):
        pn = np.zeros(len(held))
        with torch.no_grad():
            for s in range(0, len(held) - 1, a.seq):
                x = torch.from_numpy(held[s : s + a.seq + 1]).to(dev_)
                with amp:
                    lp = torch.log_softmax(model(x[None, :-1]).logits[0].float(), -1)
                pn[s + 1 : s + len(x)] = lp[torch.arange(len(x) - 1), x[1:]].exp().double().cpu().numpy()
        return np.maximum(pn[1:], 1e-12)

    def evaluate():
        model.eval()
        pn = {k: network_probabilities(v) for k, v in parts.items()}
        model.train()
        np.savez(out / "evals" / f"step_{step:08d}.npz", dev=pn["dev"].astype(np.float32), test=pn["test"].astype(np.float32))
        res = {}
        for kind in ("frozen", "learning"):
            res[f"share_{kind}"] = fit_share(pm[f"dev_{kind}"], pn["dev"])
        for k in parts:
            per = lambda p: float(-np.log2(p).mean() * tokens_per_character[k])
            res[k] = dict(network=per(pn[k]))
            for kind in ("frozen", "learning"):
                w = res[f"share_{kind}"]
                res[k][f"joined_{kind}"] = per(w * pm[f"{k}_{kind}"] + (1 - w) * pn[k])
                res[k][f"memory_{kind}"] = per(pm[f"{k}_{kind}"])
        return res

    gen = torch.Generator().manual_seed(a.seed + step)
    if sample_state is not None:
        gen.set_state(sample_state.cpu())
    last_eval, t_run = (trained if step else -1e9), time.time()
    model.train()
    while True:
        now = trained + (time.time() - t_run)
        if now - last_eval >= a.eval_minutes * 60 or now >= budget:
            rec = dict(mode=a.mode, step=step, trained_seconds=round(now, 1), memory_seconds=memory_seconds, tokens_seen=step * a.batch * a.seq, bits_per_character=evaluate())
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(json.dumps(rec))
            staged = ckpt.with_suffix(".next.pt")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, sample_state=gen.get_state(), trained_seconds=now), staged)
            staged.replace(ckpt)
            last_eval = now
            if now >= budget:
                break
            t_run, trained = time.time(), now  # the time spent evaluating is not counted as training
        lr = a.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, now / budget))))
        for g in opt.param_groups:
            g["lr"] = lr
        s = torch.randint(0, len(tr) - a.seq - 1, (a.batch,), generator=gen)
        idx = s[:, None] + torch.arange(a.seq + 1)[None, :]
        x = tr[idx].to(dev_)
        with amp:
            logits = model(x[:, :-1]).logits.float()
        lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None]).squeeze(2)
        if a.mode == "plain":
            loss = -lp.mean()
        else:  # the loss of the joined prediction; where the memory gives no score the network stands alone
            p_mem = pmt[idx[:, 1:]].to(dev_)
            joined = torch.logaddexp(torch.log(a.share * p_mem + 1e-30), math.log(1 - a.share) + lp)
            loss = -torch.where(p_mem > 0, joined, lp).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1


if __name__ == "__main__":
    main()
