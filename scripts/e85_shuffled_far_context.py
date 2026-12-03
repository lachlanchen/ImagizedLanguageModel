"""E85 (registered: references/shuffled_far_context_protocol.md): what a trained network keeps of far context when
its order is destroyed. MiniMind as released, forward only, reads the same eight targets of each case with the tokens
that stand farther back than the near window in order, removed, shuffled, shuffled in pieces of eight, replaced by
another passage's, and with the near window itself shuffled. By IlmTheory.Shuffle the loss with shuffled far tokens is
an upper bound on the loss of the best reader of a bag.

    python3 -W ignore scripts/e85_shuffled_far_context.py run      # every condition, resumable
    python3 -W ignore scripts/e85_shuffled_far_context.py          # assemble the frozen result
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M, D = ROOT / "data/minimind", ROOT / "data/e85"
EVID = ROOT / "references/evidence/e85_shuffled_far_context"
SEED, J, NEAR, FIRST, LAST, PIECE = 85, 8, 16, 80, 500, 8
TEXTS = (("own", 800), ("wikipedia", 400))
# condition, number of orders, how many targets are scored
CONDITIONS = (("A", 1, J), ("N16", 1, J), ("N64", 1, J), ("S16", 4, J), ("P16", 4, J), ("S64", 2, J), ("R16", 1, J), ("X", 1, 1))
CODE = {name: i for i, (name, _, _) in enumerate(CONDITIONS)}
LINE_END, BATCH_TOKENS, STOP_AFTER = 201, 8192, 3 * 3600


def tokens_of(text):
    if text == "own":
        info = json.loads((ROOT / "data/e65/tokens.json").read_text())
        return np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[info["slice_start"] :], np.int64)
    return np.load(M / "wiki_test_65536_tokens.npy").astype(np.int64)


def cases_of(text, n):
    """The drawn cases of a text: (start of the passage in the stream, first target counted from that start)."""
    t = tokens_of(text)
    ends = np.flatnonzero(t == LINE_END)
    starts = np.r_[0, ends[:-1] + 1]
    pairs = []
    for s, e in zip(starts, ends):
        top = min(e - s, LAST) - J
        if top >= FIRST:
            pairs.extend((int(s), int(t0)) for t0 in range(FIRST, top + 1))
    pairs = np.asarray(pairs, np.int64)
    pick = np.random.default_rng([SEED, TEXTS.index((text, n))]).choice(len(pairs), n, replace=False)
    return t, pairs[np.sort(pick)], len(pairs)


def context(t, cases, i, cond, order, text_index):
    """The tokens that stand before the scored targets of case i in a condition (without the start-of-text token),
    and how many of the last places of the input are scored."""
    s, t0 = int(cases[i, 0]), int(cases[i, 1])
    line = t[s : s + t0 + J]  # the passage from its start to its last target
    rng = np.random.default_rng([SEED, text_index, i, CODE[cond], order])
    tail = line[t0 - NEAR : t0 + J - 1]  # the near window and the targets but the last (which is only predicted)
    far = line[: t0 - NEAR]
    if cond == "A":
        return line[: t0 + J - 1]
    if cond == "N16":
        return tail
    if cond == "N64":
        return line[t0 - 64 : t0 + J - 1]
    if cond == "S16":
        return np.concatenate([rng.permutation(far), tail])
    if cond == "P16":
        cuts = list(range(len(far), 0, -PIECE))
        pieces = [far[max(0, c - PIECE) : c] for c in cuts]
        return np.concatenate([pieces[k] for k in rng.permutation(len(pieces))] + [tail])
    if cond == "S64":
        return np.concatenate([rng.permutation(line[: t0 - 64]), line[t0 - 64 : t0 + J - 1]])
    if cond == "R16":
        k = (i + 1) % len(cases)
        while cases[k, 0] == s:  # the next case that comes from another passage
            k = (k + 1) % len(cases)
        s2, t2 = int(cases[k, 0]), int(cases[k, 1])
        other = t[s2 : s2 + t2 - NEAR]
        return np.concatenate([other[-len(far) :], tail])
    if cond == "X":
        return np.concatenate([far, rng.permutation(line[t0 - NEAR : t0])])
    raise ValueError(cond)


def score(model, bos, inputs, wanted):
    """Bits of the wanted tokens: inputs[i] is the context of case i, wanted[i] the tokens that follow its last
    len(wanted[i]) places one by one (the last wanted token follows the last place)."""
    import torch

    out = [None] * len(inputs)
    order = np.argsort([len(x) for x in inputs], kind="stable")
    b = 0
    with torch.no_grad():
        while b < len(order):
            take = [order[b]]
            while b + len(take) < len(order) and (len(take) + 1) * (len(inputs[order[b + len(take)]]) + 1) <= BATCH_TOKENS:
                take.append(order[b + len(take)])
            width = max(len(inputs[i]) for i in take) + 1
            x = np.zeros((len(take), width), np.int64)
            for r, i in enumerate(take):
                x[r, 0] = bos
                x[r, 1 : len(inputs[i]) + 1] = inputs[i]
            logits = model(torch.from_numpy(x)).logits
            for r, i in enumerate(take):
                n, k = len(inputs[i]) + 1, len(wanted[i])
                lp = torch.log_softmax(logits[r, n - k : n].double(), -1)
                out[i] = (-lp[torch.arange(k), torch.from_numpy(np.asarray(wanted[i]))] / math.log(2)).numpy()
            b += len(take)
    return np.stack(out)


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    D.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    bos, t0 = tok.bos_token_id, time.time()
    for text_index, (text, n) in enumerate(TEXTS):
        t, cases, eligible = cases_of(text, n)
        np.save(D / f"{text}_cases.npy", cases)
        (D / f"{text}_eligible.json").write_text(json.dumps(dict(eligible=int(eligible), drawn=int(n))) + "\n")
        for cond, orders, scored in CONDITIONS:
            for order in range(orders):
                out = D / f"{text}_{cond}_{order}.npy"
                if out.exists():
                    continue
                if time.time() - t0 > STOP_AFTER:
                    raise SystemExit("three hours: stopped, unfinished")
                c0 = time.process_time()
                inputs = [context(t, cases, i, cond, order, text_index) for i in range(n)]
                wanted = []
                for i in range(n):
                    s, first = int(cases[i, 0]), int(cases[i, 1])
                    wanted.append(t[s + first : s + first + scored])
                bits = score(model, bos, inputs, wanted)
                np.save(out, bits)
                print(json.dumps(dict(text=text, condition=cond, order=order, bits_per_token=round(float(bits.mean()), 4), mean_input_tokens=round(float(np.mean([len(x) for x in inputs])), 1), cpu_seconds=round(time.process_time() - c0), wall_seconds=round(time.time() - t0))), flush=True)
    print("done", flush=True)


def interval(values, rng):
    """The mean of a per-case quantity with a 95% interval by resampling cases."""
    v = np.asarray(values, np.float64)
    draws = v[rng.integers(0, len(v), (1000, len(v)))].mean(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(mean=float(v.mean()), low=float(lo), high=float(hi))


def share(n16, a, cond, rng):
    """(N16 - condition) / (N16 - A) with an interval by resampling cases (per-case means over the targets)."""
    n16, a, cond = (np.asarray(x, np.float64) for x in (n16, a, cond))
    pick = rng.integers(0, len(a), (1000, len(a)))
    num, den = (n16 - cond)[pick].mean(1), (n16 - a)[pick].mean(1)
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    return dict(share=float((n16 - cond).mean() / (n16 - a).mean()), low=float(lo), high=float(hi))


def assemble():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    res = dict(seed=SEED, targets_per_case=J, near_window=NEAR, piece=PIECE, texts={})
    for text, n in TEXTS:
        rng = np.random.default_rng([SEED, 1000 + TEXTS.index((text, n))])
        got = {}
        for cond, orders, _ in CONDITIONS:
            got[cond] = np.stack([np.load(D / f"{text}_{cond}_{o}.npy") for o in range(orders)])  # orders, cases, targets
        cases = np.load(D / f"{text}_cases.npy")
        per = {}  # per-case bits (mean over the eight targets)
        for cond in ("A", "N16", "N64", "R16"):
            per[cond] = got[cond][0].mean(1)
        for cond in ("S16", "P16", "S64"):
            per[cond + " one order"] = got[cond].mean(0).mean(1)
            if got[cond].shape[0] == 4:
                per[cond + " four orders averaged"] = (-np.log2(np.mean(2.0 ** -got[cond], axis=0))).mean(1)
                per[cond + " two orders averaged"] = (-np.log2(np.mean(2.0 ** -got[cond][:2], axis=0))).mean(1)
        first = {c: got[c][0][:, 0] for c in ("A", "N16")}  # the first target only
        first["S16 one order"] = got["S16"][:, :, 0].mean(0)
        first["X"] = got["X"][0][:, 0]
        r = dict(cases=int(n), eligible=json.loads((D / f"{text}_eligible.json").read_text())["eligible"], mean_tokens_before_first_target=float(cases[:, 1].mean()))
        r["bits_per_token"] = {c: interval(v, rng) for c, v in per.items()}
        r["above_A"] = {c: interval(v - per["A"], rng) for c, v in per.items() if c != "A"}
        r["share_kept"] = {c: share(per["N16"], per["A"], v, rng) for c, v in per.items() if c not in ("A", "N16")}
        r["piece_below_token"] = interval(per["S16 four orders averaged"] - per["P16 four orders averaged"], rng)
        r["averaging_four_orders_gains"] = {c: interval(per[c + " one order"] - per[c + " four orders averaged"], rng) for c in ("S16", "P16")}
        r["first_target"] = dict(bits={c: interval(v, rng) for c, v in first.items()}, X_above_A=interval(first["X"] - first["A"], rng), S16_above_A=interval(first["S16 one order"] - first["A"], rng), N16_above_A=interval(first["N16"] - first["A"], rng))
        pick = rng.integers(0, n, (1000, n))
        ratio = (first["X"] - first["A"])[pick].mean(1) / (first["S16 one order"] - first["A"])[pick].mean(1)
        r["first_target"]["X_over_S16"] = dict(ratio=float((first["X"] - first["A"]).mean() / (first["S16 one order"] - first["A"]).mean()), low=float(np.percentile(ratio, 2.5)), high=float(np.percentile(ratio, 97.5)))
        r["by_depth"] = []
        for lo, hi in ((80, 160), (160, 320), (320, 501)):
            m = (cases[:, 1] >= lo) & (cases[:, 1] < hi)
            if m.sum() >= 20:
                worth = float((per["N16"][m] - per["A"][m]).mean())
                r["by_depth"].append(dict(first_target_from=lo, to=hi, cases=int(m.sum()), far_context_is_worth=worth, share_kept={c: float((per["N16"][m] - per[c][m]).mean() / worth) for c in ("S16 four orders averaged", "P16 four orders averaged", "S64 one order", "R16")}))
        res["texts"][text] = r
    own = res["texts"]["own"]
    res["predictions"] = {
        "1 far context is worth at least 0.8 bits per token": own["above_A"]["N16"]["mean"] >= 0.8,
        "2 a bag of single tokens keeps a third or more": own["share_kept"]["S16 four orders averaged"]["share"] >= 1 / 3,
        "3 a bag of pieces of eight keeps two thirds or more, and more than the bag of tokens": own["share_kept"]["P16 four orders averaged"]["share"] >= 2 / 3 and own["piece_below_token"]["mean"] > 0,
        "4 beyond sixty-four tokens order is worth at most 0.15 bits": own["above_A"]["S64 one order"]["mean"] <= 0.15,
        "5 the far part of another passage keeps at most a tenth": own["share_kept"]["R16"]["share"] <= 0.1,
        "6 on the first target, shuffling the near window costs at least three times shuffling the far part": own["first_target"]["X_over_S16"]["ratio"] >= 3,
    }
    res["predictions_held"] = int(sum(res["predictions"].values()))
    p16, s16 = own["share_kept"]["P16 four orders averaged"]["share"], own["share_kept"]["S16 four orders averaged"]["share"]
    res["decision"] = dict(
        a_bag_of_pieces_of_eight_keeps_two_thirds=bool(res["predictions"]["3 a bag of pieces of eight keeps two thirds or more, and more than the bag of tokens"]),
        a_bag_of_single_tokens_keeps_half=bool(s16 >= 0.5),
        the_network_loses_most_when_order_is_destroyed=bool(p16 < 1 / 3),
    )
    res["decision"]["no_statement_about_sufficiency"] = not (res["decision"]["a_bag_of_pieces_of_eight_keeps_two_thirds"] or res["decision"]["the_network_loses_most_when_order_is_destroyed"])
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for text, _ in TEXTS:
        np.savez_compressed(EVID / f"{text}_bits.npz", cases=np.load(D / f"{text}_cases.npy"), **{f"{c}_{o}": np.load(D / f"{text}_{c}_{o}.npy").astype(np.float32) for c, orders, _ in CONDITIONS for o in range(orders)})
    print(json.dumps(dict(predictions=res["predictions"], decision=res["decision"]), indent=1, ensure_ascii=False))
    for text, _ in TEXTS:
        r = res["texts"][text]
        print(text, {c: round(v["mean"], 3) for c, v in r["bits_per_token"].items()})
        print(text, "share kept", {c: round(v["share"], 3) for c, v in r["share_kept"].items()})


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
