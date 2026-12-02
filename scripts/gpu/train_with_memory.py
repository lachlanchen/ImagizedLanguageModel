"""A small GPT trained with or without a memory written in one pass. For one consumer GPU; runs on CPU as a smoke test.

  --mode plain    the network alone, ordinary next-token training (the baseline: MiniMind's architecture)
  --mode memory   the same network trained beside the count memory of this project: its loss is that of the
                  joined prediction a * P_memory + (1 - a) * P_network, so a token the memory already predicts
                  asks little of the network
  --mode mixer    the same, beside the view mixer (ilm/mixer.py) reading the same tokens: it predicts every token
                  before learning from it, so one pass in order scores every training token honestly, and its
                  tables are 5 GB whatever the length of the text (E66)

The memory's probability of every training token comes from a memory that has not seen that token (the text is cut
into --folds blocks; each block is scored by a memory written from the others). Held-out text is scored by the memory
of all the training text. Every --eval-minutes the script logs bits per character of the network alone and of the
join on the held-out text, with seconds of training so far, to <out>/log.jsonl, and saves a checkpoint.

Example (MiniMind2-Small's shape, its tokenizer in ./tok):
  python3 scripts/gpu/train_with_memory.py --mode memory --train train.txt --heldout heldout.txt --tokenizer ./tok \
      --hidden 512 --layers 8 --hours 1 --out runs/memory
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def tokens_of(path, tok, cache):
    cache = Path(cache)
    if cache.exists():
        return np.load(cache).astype(np.int64)
    ids = np.asarray(tok(Path(path).read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"], np.int32)
    np.save(cache, ids)
    return ids.astype(np.int64)


def memory_probabilities(train, held, vocab, folds, log):
    """P_memory of every training token (from a memory that has not seen it) and of every held-out token. Zero where the memory gives no score."""
    from ilm.reader import Reader

    def build(stream):
        cut = int(len(stream) * 0.97)
        return Reader.build(stream[:cut], [str(i) for i in range(vocab)], stream[cut:], copy=True, log=lambda m: None)

    def score(memory, stream):
        f = memory._features(stream)
        p, k = memory._copy_features(stream)
        out = np.zeros(len(stream), np.float32)
        b = memory._bits(f, p, k).reshape(-1)
        out[1 : len(b) + 1] = 2.0 ** (-b)
        return out

    pm = np.zeros(len(train), np.float32)
    edges = np.linspace(0, len(train), folds + 1).astype(int)
    for k in range(folds):
        a, b = edges[k], edges[k + 1]
        pm[a:b] = score(build(np.concatenate([train[:a], train[b:]])), train[a:b])
        log(f"memory for block {k + 1} of {folds}")
    return pm, score(build(train), held)


def mixer_probabilities(train, held, vocab, tok, log, bits=24, settings="e64"):
    """P_mixer of every training token and then of every held-out token: what the view mixer gave the token before learning from it."""
    from ilm import mixer

    first = train[: min(len(train), 6477372)]  # the signs' code is built from the first tokens only
    counts = np.bincount(first, minlength=vocab)
    same = [(0, ()), (0, (1,)), (0, (1, 2))]
    opening = [((0,), ()), ((0,), (1,)), ((0, 1), ()), ((0, 1), (1,)), ((0,), (1, 2))] if settings == "e70" else ()
    table = mixer.views(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=same, stretch=same, opening=opening)
    extra = {}
    if settings == "e70":  # the settings of E70 for a large text: compact cells with E68's layout, the passage superposed, how the passage began
        order = (table["offs"] > 0).sum(1)
        with_mark = (table["auxc"] < 0).any(1) & (order > 0)
        extra = dict(compact=2, more_bits=[2 if (table["chain"][i] == 1 and order[i] >= 2) else (-2 if with_mark[i] else 0) for i in range(len(order))], bag=16, bag_bits=24)
    line_end = tok("\n", add_special_tokens=False)["input_ids"]
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, vocab)), table, content=mixer.content_signs(counts), page_sign=line_end[0] if len(line_end) == 1 else -1,
                    bits=bits, high=2, match_min=4, stretch_len=4096, **extra)
    ids = np.concatenate([train, held])
    got = np.zeros(len(ids), np.float32)
    step = 1 << 22
    for a in range(0, len(ids), step):
        got[a : a + step] = m.read(ids, a, min(a + step, len(ids)))
        log(f"mixer: {min(a + step, len(ids)):,} of {len(ids):,} tokens read, {float(got[a : a + step].mean()):.3f} bits per token on the last stretch")
    p = (2.0 ** (-got.astype(np.float64))).astype(np.float32)
    return p[: len(train)], p[len(train) :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plain", "memory", "mixer"), required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--eval-minutes", type=float, default=5.0)
    ap.add_argument("--share", type=float, default=0.3, help="the memory's share a in the joined prediction during training")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--mixer-settings", choices=("e64", "e70"), default="e64", help="the view mixer's settings in --mode mixer: e64 as registered for E66, or e70 (for a large text, once E70 has decided)")
    ap.add_argument("--mixer-bits", type=int, default=24, help="log2 of the cells of a view's table in --mode mixer (24: about 5 GB in all; 22 for a small machine or a toy run)")
    ap.add_argument("--also-join", default="", help="a memory_probabilities.npz of another run: the network trained here is also scored joined with that memory (its share fitted as for the join), so a network trained alone can be compared as a partner with one trained beside the memory")
    ap.add_argument("--threads", type=int, default=0, help="torch threads on a CPU (0: torch's default)")
    ap.add_argument("--train-tokens", type=int, default=0, help="use only the first N training tokens (0: all)")
    ap.add_argument("--heldout-tokens", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda m: print(f"[{time.time() - t_start:7.0f}s] {m}", flush=True)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    vocab = len(tok)
    train = tokens_of(a.train, tok, out / "train_tokens.npy")
    train = train[: a.train_tokens] if a.train_tokens else train
    held_text = Path(a.heldout).read_text(encoding="utf-8")
    held = np.asarray(tok(held_text, add_special_tokens=False)["input_ids"], np.int64)
    chars_per_token = len(held_text) / len(held)
    held = held[: a.heldout_tokens]
    log(f"{len(train):,} training tokens, {len(held):,} held-out tokens, {chars_per_token:.3f} characters per token, device {dev}")
    if a.threads:
        torch.set_num_threads(a.threads)
    pm_train = pm_held = None
    memory_seconds = 0.0
    other_held = np.load(a.also_join)["held"][: len(held)] if a.also_join else None
    if a.mode in ("memory", "mixer"):
        t0 = time.time()
        cache = out / "memory_probabilities.npz"
        if cache.exists():
            z = np.load(cache)
            pm_train, pm_held = z["train"], z["held"]
        else:
            pm_train, pm_held = memory_probabilities(train, held, vocab, a.folds, log) if a.mode == "memory" else mixer_probabilities(train, held, vocab, tok, log, a.mixer_bits, a.mixer_settings)
            np.savez(cache, train=pm_train, held=pm_held)
        memory_seconds = time.time() - t0
        log(f"memory written and all tokens scored in {memory_seconds:.0f} s; its bits per character on held-out text: {float(-np.log2(np.maximum(pm_held[1:], 1e-12)).mean()) / chars_per_token:.3f}")
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=a.hidden, intermediate_size=int(a.hidden * 2.75), num_hidden_layers=a.layers, num_attention_heads=a.heads, num_key_value_heads=a.kv_heads,
                      max_position_embeddings=max(a.seq, 1024), rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=tok.bos_token_id or 1, eos_token_id=tok.eos_token_id or 2)
    model = LlamaForCausalLM(cfg).to(dev)
    log(f"network: {sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ckpt = out / "checkpoint.pt"
    step, trained = 0, 0.0
    sample_state = None
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, trained = ck["step"], ck["trained_seconds"]
        sample_state = ck.get("sample_state")
        log(f"resumed at step {step}, {trained:.0f} s trained")
    budget = a.hours * 3600
    tr = torch.from_numpy(train)
    pmt = torch.from_numpy(pm_train) if pm_train is not None else None
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)

    def evaluate():
        model.eval()
        pn = np.zeros(len(held))
        with torch.no_grad():
            for s in range(0, len(held) - 1, a.seq):
                x = torch.from_numpy(held[s : s + a.seq + 1]).to(dev)
                with amp:
                    lp = torch.log_softmax(model(x[None, :-1]).logits[0].float(), -1)
                pn[s + 1 : s + len(x)] = lp[torch.arange(len(x) - 1), x[1:]].exp().double().cpu().numpy()
        model.train()
        pn = np.maximum(pn[1:], 1e-12)
        res = dict(network=float(-np.log2(pn).mean() / chars_per_token),
                   network_second_half=float(-np.log2(pn[len(pn) // 2:]).mean() / chars_per_token))
        if pm_held is not None:
            pm = pm_held[1:].astype(np.float64)
            half = len(pn) // 2
            w = 0.5
            for _ in range(60):  # the memory's share, fitted on the first half of the held-out tokens; the join is scored on the second half
                w = float(np.mean(w * pm[:half] / (w * pm[:half] + (1 - w) * pn[:half])))
            res.update(memory=float(-np.log2(np.maximum(pm[half:], 1e-12)).mean() / chars_per_token), network_second_half=float(-np.log2(pn[half:]).mean() / chars_per_token),
                       joined=float(-np.log2(w * pm[half:] + (1 - w) * pn[half:]).mean() / chars_per_token), share=w)
        if other_held is not None:  # the network joined with another run's memory, in the same way
            pm = np.maximum(other_held[1:].astype(np.float64), 0.0)
            half = len(pn) // 2
            w = 0.5
            for _ in range(60):
                w = float(np.mean(w * pm[:half] / (w * pm[:half] + (1 - w) * pn[:half])))
            res.update(other_memory=float(-np.log2(np.maximum(pm[half:], 1e-12)).mean() / chars_per_token), network_second_half=float(-np.log2(pn[half:]).mean() / chars_per_token),
                       joined_with_other_memory=float(-np.log2(w * pm[half:] + (1 - w) * pn[half:]).mean() / chars_per_token), other_share=w)
        return res

    gen = torch.Generator().manual_seed(a.seed + step)
    if sample_state is not None:
        gen.set_state(sample_state.cpu())
    last_eval, t_run = (trained if step else -1e9), time.time()
    model.train()
    while True:
        now = trained + (time.time() - t_run)
        if now - last_eval >= a.eval_minutes * 60 or now >= budget:
            rec = dict(mode=a.mode, step=step, trained_seconds=round(now, 1), memory_seconds=round(memory_seconds, 1), tokens_seen=step * a.batch * a.seq, bits_per_character=evaluate())
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(json.dumps(rec))
            staged = ckpt.with_suffix(".next.pt")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step,
                            sample_state=gen.get_state(), trained_seconds=now), staged)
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
        x = tr[idx].to(dev)
        with amp:
            logits = model(x[:, :-1]).logits.float()
        lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None]).squeeze(2)
        if a.mode == "plain":
            loss = -lp.mean()
        else:  # the loss of the joined prediction; where the memory gives no score the network stands alone
            pm = pmt[idx[:, 1:]].to(dev)
            joined = torch.logaddexp(torch.log(a.share * pm + 1e-30), math.log(1 - a.share) + lp)
            loss = -torch.where(pm > 0, joined, lp).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1


if __name__ == "__main__":
    main()
