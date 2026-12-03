"""E84: are sums and pointers a sufficient record of far context at the grain of tokens?

Protocol: references/far_records_at_token_grain_protocol.md (registered before this file was written).

Five networks of one shape, trained on the same targets in the same order, that differ only in what they are
given of the context farther back than sixteen tokens:

  N   the 16 tokens before the target
  B   and a bag: the sum of the images of the far tokens of the passage
  F   and four fading sums of those images (half-lives 8, 32, 128 tokens, and no fading)
  FI  and two pointers: the token that followed the last earlier occurrence of the last token, and of the last two
  A   every token of the passage before the target, in order

A passage is a line of MiniMind's file (it ends in the tokenizer's line-end token). A position is eligible when
16 to 511 tokens of its own line stand before it. Data: the directory written by prepare_like_text.py --setting B.

  python3 scripts/gpu/far_records.py --data runs/e66b_B/data --tokenizer ./tok --arm N --out runs/e84/N
  ... the same for B, F, FI and A (an arm resumes from its checkpoint; it refuses to run when its result exists)
  python3 scripts/gpu/far_records.py --assemble runs/e84 --out references/evidence/e84_far_records

Smaller --steps, --hidden, --layers, --lines, --per-line, --train-tokens and --line-end/--vocab without a tokenizer
exist for a smoke test only and are recorded in the result.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

ARMS = ("N", "B", "F", "FI", "A")
NEAR, REACH, SLOTS = 16, 511, 6  # tokens given to every arm; the farthest token back that any arm may see; slots before the tokens
HALF_LIVES = (8.0, 32.0, 128.0, 0.0)  # 0: no fading
BINS = ((16, 31), (32, 63), (64, 127), (128, 511))
FAR = REACH - NEAR  # at most 495 far tokens


def place_in_line(tokens, line_end):
    """For every token, how many tokens of its own line stand before it (capped at 65,535). A line-end token ends its line."""
    out = np.empty(len(tokens), np.uint16)
    last = -1  # index of the last line-end token seen
    for a in range(0, len(tokens), 1 << 24):
        t = np.asarray(tokens[a : a + (1 << 24)])
        idx = np.arange(a, a + len(t), dtype=np.int64)
        ends = np.where(t == line_end, idx, -1)
        upto = np.maximum.accumulate(ends)  # the last line end at or before each place
        before = np.empty(len(t), np.int64)  # the last line end strictly before each place
        before[0] = last
        before[1:] = np.maximum(upto[:-1], last)
        out[a : a + len(t)] = np.minimum(idx - before - 1, 65535)
        last = max(last, int(upto[-1]))
    return out


def eligible(place):
    return (place >= NEAR) & (place <= REACH)


class Sampler:
    """The targets of a step, the same in every arm: 64 passages drawn by eligible positions, 16 eligible targets in each."""

    def __init__(self, tokens, place, line_end, seed, lines, per_line):
        self.tokens, self.place, self.line_end, self.seed, self.lines, self.per_line = tokens, place, line_end, seed, lines, per_line

    def step(self, step):
        rng = np.random.default_rng([self.seed, step])
        anchors = np.empty(0, np.int64)
        while len(anchors) < self.lines:
            t = rng.integers(0, len(self.tokens), 4 * self.lines)
            anchors = np.concatenate([anchors, t[eligible(self.place[t])]])
        anchors = anchors[: self.lines]
        starts = anchors - self.place[anchors].astype(np.int64)
        targets = np.empty((self.lines, self.per_line), np.int64)
        for i, (s, t) in enumerate(zip(starts, anchors)):
            stop = min(s + REACH + 1, len(self.tokens))  # one past the last eligible place of this line
            line = np.asarray(self.tokens[t:stop])
            ends = np.flatnonzero(line == self.line_end)
            if len(ends):
                stop = t + int(ends[0]) + 1
            targets[i] = rng.integers(s + NEAR, stop, self.per_line)
        return starts, targets


def windows(tokens, place, targets):
    """For every target: the 16 tokens before it, the far tokens of its passage with their distance back, and the two pointers."""
    t = np.asarray(targets, np.int64).reshape(-1)
    idx = t[:, None] - REACH + np.arange(REACH)[None, :]
    ctx = np.asarray(tokens[np.maximum(idx, 0)]).astype(np.int64)  # column REACH-1 is the token before the target
    valid = np.arange(REACH)[None, :] >= (REACH - place[t].astype(np.int64))[:, None]  # inside the target's own line
    near = ctx[:, FAR:]
    far, far_ok = ctx[:, :FAR], valid[:, :FAR]
    last, second = ctx[:, REACH - 1 : REACH], ctx[:, REACH - 2 : REACH - 1]
    m1 = (ctx[:, : REACH - 1] == last) & valid[:, : REACH - 1]  # places j < t-1 holding the last token
    m2 = np.zeros_like(m1)
    m2[:, 1:] = m1[:, 1:] & (ctx[:, : REACH - 2] == second) & valid[:, : REACH - 2]  # and before them the token before the last
    pointers = np.full((len(t), 2), -1, np.int64)
    rows = np.arange(len(t))
    for k, m in enumerate((m1, m2)):
        has = m.any(1)
        col = (REACH - 2) - np.argmax(m[:, ::-1], 1)  # the last such place
        pointers[has, k] = ctx[rows[has], col[has] + 1]
    return near, far, far_ok, pointers


def far_weights(far_ok):
    """For each half-life, the weight of every far token (the nearest far token has distance 0), of unit length."""
    d = (FAR - 1 - np.arange(FAR))[None, :].astype(np.float64)
    out = []
    for h in HALF_LIVES:
        w = np.where(far_ok, 1.0 if h == 0 else 2.0 ** (-d / h), 0.0)
        norm = np.sqrt((w * w).sum(1, keepdims=True))
        out.append((w / np.maximum(norm, 1e-12)).astype(np.float32))
    return out


def build(a, vocab):
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=vocab, hidden_size=a.hidden, intermediate_size=int(a.hidden * 2.75), num_hidden_layers=a.layers, num_attention_heads=a.heads,
                      num_key_value_heads=a.kv_heads, max_position_embeddings=1024, rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = LlamaForCausalLM(cfg)  # built first, so that its starting weights are the same in every arm
            g = torch.Generator().manual_seed(a.seed + 1)
            self.slots = nn.Parameter(torch.randn(SLOTS, a.hidden, generator=g) * 0.02)
            self.far = nn.Embedding(vocab, a.hidden) if a.arm in ("B", "F", "FI") else None
            if self.far is not None:
                with torch.no_grad():
                    self.far.weight.copy_(torch.randn(vocab, a.hidden, generator=g) * 0.02)
            self.pointer_kind = nn.Parameter(torch.randn(2, a.hidden, generator=g) * 0.02) if a.arm == "FI" else None

        def head(self, h):
            return self.lm.lm_head(h)

        def from_windows(self, near, far, weights, pointers):
            """Logits for the token after each window. near (n, 16); far (n, 495) with weights, a list of (n, 495); pointers (n, 2)."""
            n = near.shape[0]
            emb = self.lm.get_input_embeddings()
            slots = [self.slots[k].expand(n, -1) for k in range(SLOTS)]
            if a.arm == "B":
                slots[0] = slots[0] + nn.functional.embedding_bag(far, self.far.weight, per_sample_weights=weights[3], mode="sum")
            if a.arm in ("F", "FI"):
                for k in range(4):
                    slots[k] = slots[k] + nn.functional.embedding_bag(far, self.far.weight, per_sample_weights=weights[k], mode="sum")
            if a.arm == "FI":
                for k in range(2):
                    has = (pointers[:, k] >= 0).unsqueeze(1)
                    what = emb(pointers[:, k].clamp(min=0)) + self.pointer_kind[k]
                    slots[4 + k] = slots[4 + k] + torch.where(has, what, torch.zeros_like(what))
            x = torch.cat([torch.stack(slots, 1).to(emb.weight.dtype), emb(near)], 1)
            return self.head(self.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1])

        def from_lines(self, lines, where):
            """Arm A. lines (m, L): each passage from its start; where (m, k): how many tokens of the passage stand before each target."""
            emb = self.lm.get_input_embeddings()
            m = lines.shape[0]
            x = torch.cat([self.slots.unsqueeze(0).expand(m, -1, -1).to(emb.weight.dtype), emb(lines)], 1)
            h = self.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
            at = (SLOTS + where - 1).unsqueeze(-1).expand(-1, -1, h.shape[-1])  # the place of the token before the target
            return self.head(torch.gather(h, 1, at))

    return Net()


def lines_batch(tokens, starts, targets):
    """Arm A: every passage from its start up to the token before its last target, padded on the right."""
    starts, targets = np.asarray(starts, np.int64), np.asarray(targets, np.int64)
    length = int((targets.max(1) - starts).max())
    idx = starts[:, None] + np.arange(length)[None, :]
    lines = np.asarray(tokens[np.minimum(idx, len(tokens) - 1)]).astype(np.int64)
    return lines, targets - starts[:, None]


def held_out(data, line_end):
    """The development and test tokens as one row (the cut falls inside a line), every eligible place, and which part it is in."""
    dev, test = np.load(data / "dev_tokens.npy").astype(np.int64), np.load(data / "test_tokens.npy").astype(np.int64)
    held = np.concatenate([dev, test])
    place = place_in_line(held, line_end)
    at = np.flatnonzero(eligible(place))
    ends = np.concatenate([[0], np.cumsum(held == line_end)[:-1]])  # the number of the line each token stands in
    return held, place, at, dict(part=np.where(at < len(dev), 0, 1).astype(np.int8), line=ends[at].astype(np.int64), place=place[at].astype(np.int64))


def evaluate(net, a, held, place, at, device, amp):
    """Bits for every eligible held-out place, in the order of `at`."""
    import torch

    net.eval()
    out = np.empty(len(at), np.float32)
    with torch.no_grad():
        if a.arm == "A":
            starts_all = at - place[at].astype(np.int64)
            order = np.argsort(starts_all, kind="stable")
            uniq, first = np.unique(starts_all[order], return_index=True)
            groups = np.split(order, first[1:])  # the eligible places of each line
            for b in range(0, len(uniq), 32):
                gs = groups[b : b + 32]
                k = max(len(g) for g in gs)
                starts = uniq[b : b + 32]
                targets = np.stack([np.concatenate([at[g], np.full(k - len(g), at[g][-1])]) for g in gs])
                lines, where = lines_batch(held, starts, targets)
                with amp:
                    logits = net.from_lines(torch.from_numpy(lines).to(device), torch.from_numpy(where).to(device)).float()
                y = torch.from_numpy(held[targets]).to(device)
                nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape).cpu().numpy()
                for i, g in enumerate(gs):
                    out[g] = nll[i, : len(g)] / math.log(2)
        else:
            for b in range(0, len(at), 1024):
                t = at[b : b + 1024]
                near, far, far_ok, pointers = windows(held, place, t)
                w = [torch.from_numpy(x).to(device) for x in far_weights(far_ok)]
                with amp:
                    logits = net.from_windows(torch.from_numpy(near).to(device), torch.from_numpy(far).to(device), w, torch.from_numpy(pointers).to(device)).float()
                nll = torch.nn.functional.cross_entropy(logits, torch.from_numpy(held[t]).to(device), reduction="none")
                out[b : b + 1024] = nll.cpu().numpy() / math.log(2)
    net.train()
    return out


def run(a):
    import torch

    data, out = Path(a.data), Path(a.out)
    if (out / "result.json").exists():
        raise SystemExit(f"{out / 'result.json'} exists: this arm is done")
    (out / "evals").mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda m: print(f"[{time.time() - t_start:7.0f}s] {m}", flush=True)
    if a.line_end >= 0:
        line_end, vocab = a.line_end, a.vocab
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        ids = tok("\n", add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise SystemExit(f"the line end is not one token for this tokenizer: {ids}")
        line_end, vocab = int(ids[0]), len(tok)
    train = np.load(data / "train_tokens.npy", mmap_mode="r")
    if a.train_tokens:
        train = train[: a.train_tokens]
    train = np.ascontiguousarray(train).astype(np.uint16 if vocab <= 65536 else np.int32)
    place = place_in_line(train, line_end)
    held, held_place, at, where = held_out(data, line_end)
    share = float(eligible(place[:: max(1, len(place) // 4_000_000)]).mean())
    log(f"arm {a.arm}: {len(train):,} training tokens (about {share:.0%} eligible), {len(at):,} eligible held-out places, line end {line_end}, vocabulary {vocab}")
    np.savez(out / "evals" / "places.npz", at=at, **where)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    net = build(a, vocab).to(device)
    params = sum(p.numel() for p in net.parameters())
    log(f"network: {params:,} parameters, device {device}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    ckpt = out / "checkpoint.pt"
    step, seconds = 0, 0.0
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, seconds = ck["step"], ck["seconds"]
        log(f"resumed at step {step}")
    sampler = Sampler(train, place, line_end, a.seed, a.lines, a.per_line)
    eval_at = sorted({int(x) for x in a.eval_at.split(",") if int(x) <= a.steps} | {a.steps})
    net.train()
    t_run, running = time.time(), []
    while True:
        if step in eval_at and not (out / "evals" / f"bits_{step}.npy").exists():
            t0 = time.time()
            bits = evaluate(net, a, held, held_place, at, device, amp)
            np.save(out / "evals" / f"bits_{step}.npy", bits)
            log(json.dumps(dict(step=step, development=float(bits[where["part"] == 0].mean()), test=float(bits[where["part"] == 1].mean()), evaluation_seconds=round(time.time() - t0))))
            t_run += time.time() - t0  # evaluating is not counted as training
        if step % a.checkpoint == 0 or step >= a.steps:
            staged = ckpt.with_suffix(".next.pt")
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, seconds=seconds + time.time() - t_run), staged)
            staged.replace(ckpt)
        if step >= a.steps:
            break
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        starts, targets = sampler.step(step)
        y = torch.from_numpy(train[targets].astype(np.int64)).to(device)
        if a.arm == "A":
            lines, at_line = lines_batch(train, starts, targets)
            with amp:
                logits = net.from_lines(torch.from_numpy(lines).to(device), torch.from_numpy(at_line).to(device)).float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        else:
            near, far, far_ok, pointers = windows(train, place, targets)
            w = [torch.from_numpy(x).to(device) for x in far_weights(far_ok)]
            with amp:
                logits = net.from_windows(torch.from_numpy(near).to(device), torch.from_numpy(far).to(device), w, torch.from_numpy(pointers).to(device)).float()
            loss = torch.nn.functional.cross_entropy(logits, y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(float(loss) / math.log(2))
        if step % a.log_every == 0:
            log(json.dumps(dict(step=step, training_bits=round(float(np.mean(running)), 4), lr=round(lr, 6), trained_seconds=round(seconds + time.time() - t_run))))
            running = []
    seconds += time.time() - t_run
    man = json.loads((data / "manifest.json").read_text()) if (data / "manifest.json").exists() else {}
    res = dict(protocol="references/far_records_at_token_grain_protocol.md", arm=a.arm, steps=a.steps, parameters=params, trained_seconds=round(seconds), device=device,
               settings={k: v for k, v in vars(a).items() if k not in ("data", "out", "tokenizer", "assemble")}, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               data_manifest={k: man[k] for k in man if "sha256" in k or k in ("setting", "train_tokens", "dev_tokens", "test_tokens")},
               evaluations={str(s): dict(development=float(np.load(out / "evals" / f"bits_{s}.npy")[where["part"] == 0].mean()), test=float(np.load(out / "evals" / f"bits_{s}.npy")[where["part"] == 1].mean())) for s in eval_at})
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    log(json.dumps(res["evaluations"]))


def assemble(a):
    root, out = Path(a.assemble), Path(a.out)
    if (out / "result.json").exists():
        raise SystemExit("Frozen result present")
    arms = {k: json.loads((root / k / "result.json").read_text()) for k in ARMS}
    steps = sorted({int(s) for s in arms["N"]["evaluations"]})
    final = max(steps)
    places = {k: np.load(root / k / "evals" / "places.npz") for k in ARMS}
    for k in ARMS:
        assert np.array_equal(places[k]["at"], places["N"]["at"]), k
    P = places["N"]
    part, line, place = P["part"], P["line"], P["place"]
    bits = {k: {s: np.load(root / k / "evals" / f"bits_{s}.npy").astype(np.float64) for s in steps} for k in ARMS}

    def table(select, s):
        return {k: float(bits[k][s][select].mean()) for k in ARMS}

    def shares(select, s, resamples=1000, seed=0):
        """The share each record recovers of what all tokens are worth, with intervals by resampling passages."""
        ids, inverse = np.unique(line[select], return_inverse=True)
        sums = {k: np.bincount(inverse, bits[k][s][select], len(ids)) for k in ARMS}
        count = np.bincount(inverse, minlength=len(ids)).astype(np.float64)

        def of(w):
            n = (w * count).sum()
            m = {k: (w * sums[k]).sum() / n for k in ARMS}
            worth = m["N"] - m["A"]
            return dict(far_context_is_worth=worth, **{f"share_{k}": (m["N"] - m[k]) / worth for k in ("B", "F", "FI")}, F_below_B=m["B"] - m["F"], FI_below_F=m["F"] - m["FI"], A_below_FI=m["FI"] - m["A"])

        point = of(np.ones(len(ids)))
        rng = np.random.default_rng(seed)
        draws = [of(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(np.float64)) for _ in range(resamples)]
        return {q: dict(value=float(point[q]), low=float(np.percentile([d[q] for d in draws], 2.5)), high=float(np.percentile([d[q] for d in draws], 97.5))) for q in point}

    res = dict(protocol="references/far_records_at_token_grain_protocol.md", steps=steps, passages=dict(development=int(len(np.unique(line[part == 0]))), test=int(len(np.unique(line[part == 1])))),
               places=dict(development=int((part == 0).sum()), test=int((part == 1).sum())), parameters={k: arms[k]["parameters"] for k in ARMS}, trained_seconds={k: arms[k]["trained_seconds"] for k in ARMS},
               scripts={k: arms[k]["script_sha256"] for k in ARMS}, settings=arms["N"]["settings"], bits={}, shares={}, by_place={})
    for name, p in (("development", 0), ("test", 1)):
        res["bits"][name] = {str(s): table(part == p, s) for s in steps}
        res["shares"][name] = {str(s): shares(part == p, s) for s in steps}
        res["by_place"][name] = {f"{lo}-{hi}": dict(places=int(((part == p) & (place >= lo) & (place <= hi)).sum()), bits=table((part == p) & (place >= lo) & (place <= hi), final),
                                                    shares=shares((part == p) & (place >= lo) & (place <= hi), final)) for lo, hi in BINS}
    S, deep = res["shares"]["test"][str(final)], res["by_place"]["test"]["128-511"]["shares"]
    res["predictions"] = dict(
        far_context_is_worth_at_least_0p4_bits=bool(S["far_context_is_worth"]["value"] >= 0.4),
        a_bag_recovers_a_third=bool(S["share_B"]["value"] >= 1 / 3),
        fading_sums_recover_half_and_more_than_the_bag=bool(S["share_F"]["value"] >= 0.5 and S["F_below_B"]["value"] > 0),
        sums_and_pointers_recover_most=bool(S["share_FI"]["value"] >= 0.7),
        not_only_near_the_start=bool(deep["share_FI"]["value"] >= 0.6),
    )
    share = S["share_FI"]["value"]
    res["decisions"] = dict(records_with_fixed_work_per_token_are_sufficient_at_the_grain_of_tokens=bool(share >= 0.7), they_are_not_sufficient=bool(share < 0.5),
                            neither_statement_is_made=bool(0.5 <= share < 0.7))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(bits=res["bits"]["test"][str(final)], shares={k: round(v["value"], 3) for k, v in S.items()}, predictions=res["predictions"], decisions=res["decisions"]), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble", default="", help="the directory holding the five arms; writes result.json into --out")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--data", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lines", type=int, default=64)
    ap.add_argument("--per-line", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-at", default="5000,10000,20000")
    ap.add_argument("--checkpoint", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--train-tokens", type=int, default=0, help="only the first N training tokens (smoke test only)")
    ap.add_argument("--line-end", type=int, default=-1, help="the line-end token, with --vocab, when no tokenizer is at hand (smoke test only)")
    ap.add_argument("--vocab", type=int, default=0)
    a = ap.parse_args()
    if a.assemble:
        assemble(a)
    else:
        if not a.arm or not a.data:
            raise SystemExit("--arm and --data are needed")
        run(a)


if __name__ == "__main__":
    main()
