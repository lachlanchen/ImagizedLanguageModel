"""E88 (registered: references/words_as_the_unit_protocol.md): is the word the unit of a network's far past?

E85's network, cases and targets. The far part of each passage (everything farther back than the sixteen tokens
before the first target) is cut into units that stay whole and are put in random order, with the cuts

    W    at the boundaries of words (jieba, default dictionary and mode)
    WR   at other places, with the same lengths as W's units
    C    at the ends of clauses (punctuation, line breaks, record marks)
    CR   at other places, with the same lengths as C's units

A, N16, R16 and the single tokens in random order are read from E85's frozen arrays and the fixed runs from E87's.
E85's and E87's scripts are imported and not changed.

    python3 -W ignore scripts/e88_words_as_the_unit.py run      # every condition, resumable
    python3 -W ignore scripts/e88_words_as_the_unit.py          # assemble the frozen result
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e85_shuffled_far_context as e85  # noqa: E402
import e87_grain_of_order as e87  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/e88"
EVID, EVID85, EVID87 = ROOT / "references/evidence/e88_words_as_the_unit", e85.EVID, e87.EVID
SEED, ORDERS = 88, 4
FAMILIES = ("W", "WR", "C", "CR")
MARKS = "，。！？；：、,.!?;:\n"
RECORD = (0, 1, 2)  # the tokens that mark the start or end of a record
STOP_AFTER, REPRODUCE, TOLERANCE = 2 * 3600, 40, 0.001
J, NEAR = e85.J, e85.NEAR
_bytes, _jieba = None, None


def token_bytes():
    """The bytes each token of the network's tokenizer stands for (a byte-level code: one letter of its alphabet a
    byte; the added record marks are their own text)."""
    global _bytes
    if _bytes is None:
        spec = json.loads((e85.M / "MiniMind2-Small/tokenizer.json").read_text())
        keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
        letter, n = {b: chr(b) for b in keep}, 0
        for b in range(256):
            if b not in letter:
                letter[b] = chr(256 + n)
                n += 1
        byte_of = {c: b for b, c in letter.items()}
        added = {a["id"]: a["content"] for a in spec["added_tokens"]}
        vocab = spec["model"]["vocab"]
        out = [b""] * len(vocab)
        for s, i in vocab.items():
            out[i] = added[i].encode() if i in added else bytes(byte_of[c] for c in s)
        _bytes = out
    return _bytes


def segmenter():
    global _jieba
    if _jieba is None:
        import jieba

        jieba.setLogLevel(60)
        jieba.initialize()
        _jieba = jieba
    return _jieba


def word_lengths(far):
    """Lengths, in tokens, of the units of the far part cut at every boundary between tokens that is also a boundary
    between words. The far part begins a passage, so its bytes are text except, at most, a character cut at its end."""
    B = [token_bytes()[int(i)] for i in far]
    raw = b"".join(B)
    text = raw.decode("utf-8", errors="ignore")
    assert raw.startswith(text.encode()) and len(raw) - len(text.encode()) < 4
    ends, pos = set(), 0
    for w in segmenter().cut(text):
        pos += len(w.encode())
        ends.add(pos)
    after = np.cumsum([len(b) for b in B])
    cuts = [k + 1 for k, e in enumerate(after) if int(e) in ends]
    if not cuts or cuts[-1] != len(far):
        cuts.append(len(far))
    return np.diff([0] + cuts)


def clause_lengths(far):
    """Lengths of the units cut after every token whose text ends in a mark, and around a record mark."""
    B = token_bytes()
    cuts = []
    for k, i in enumerate(far):
        i = int(i)
        if i in RECORD:
            if k and (not cuts or cuts[-1] != k):
                cuts.append(k)
            cuts.append(k + 1)
        else:
            last = B[i].decode("utf-8", errors="ignore")[-1:]  # empty for a token that is part of a character
            if last and last in MARKS:
                cuts.append(k + 1)
    if not cuts or cuts[-1] != len(far):
        cuts.append(len(far))
    return np.diff([0] + cuts)


def units(far, family):
    return word_lengths(far) if family[0] == "W" else clause_lengths(far)


def context(t, cases, i, family, order, text_index):
    """The tokens that stand before the scored targets of case i (without the start-of-text token)."""
    s, t0 = int(cases[i, 0]), int(cases[i, 1])
    line = t[s : s + t0 + J]
    tail, far = line[t0 - NEAR : t0 + J - 1], line[: t0 - NEAR]
    rng = np.random.default_rng([SEED, text_index, i, FAMILIES.index(family), order])
    lengths = units(far, family)
    if family.endswith("R"):
        lengths = rng.permutation(lengths)  # as many units of each length, their cuts where chance puts them
    edges = np.concatenate([[0], np.cumsum(lengths)])
    pieces = [far[a:b] for a, b in zip(edges[:-1], edges[1:])]
    return np.concatenate([pieces[k] for k in rng.permutation(len(pieces))] + [tail])


def check(t, cases, text_index, n=60):
    """On real cases: the bytes of the tokens are the tokenizer's text; each family keeps the tokens and the near
    window and moves whole units; W and WR, C and CR have the same lengths; W's units are whole words."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(e85.M / "MiniMind2-Small")
    B = token_bytes()
    for i in range(n):
        s, t0 = int(cases[i, 0]), int(cases[i, 1])
        far = t[s : s + t0 - NEAR]
        raw = b"".join(B[int(x)] for x in far)
        assert raw.decode("utf-8", errors="ignore") == tok.decode(far.tolist()).rstrip("�") or raw.decode("utf-8", errors="replace") == tok.decode(far.tolist())
        for fam in FAMILIES:
            lengths = units(far, fam)
            assert lengths.sum() == len(far) and lengths.min() >= 1
            x = context(t, cases, i, fam, i % ORDERS, text_index)
            assert len(x) == t0 + J - 1 and np.array_equal(x[len(far) :], t[s + t0 - NEAR : s + t0 + J - 1])
            assert np.array_equal(np.sort(x[: len(far)]), np.sort(far))
        w = word_lengths(far)
        words, pos = set(), 0
        for piece in segmenter().cut(raw.decode("utf-8", errors="ignore")):
            pos += len(piece.encode())
            words.add(pos)
        at = np.cumsum([len(B[int(x)]) for x in far])[np.cumsum(w)[:-1] - 1]
        assert all(int(a) in words for a in at)  # every cut of W is a boundary between words
        rng = np.random.default_rng([SEED, text_index, i, 1, 0])
        assert sorted(rng.permutation(w).tolist()) == sorted(w.tolist())
    print("rearrangements checked on", n, "cases", flush=True)


def statistics(t, cases):
    out = {}
    for fam in ("W", "C"):
        lengths = np.concatenate([units(t[int(s) : int(s) + int(t0) - NEAR], fam) for s, t0 in cases])
        out[fam] = dict(units=int(len(lengths)), units_a_case=float(len(lengths) / len(cases)), mean_tokens=float(lengths.mean()),
                        share_of_single_tokens=float((lengths == 1).mean()), share_of_tokens_in_single_token_units=float((lengths == 1).sum() / lengths.sum()),
                        longest=int(lengths.max()), lengths={str(k): int((lengths == k).sum()) for k in range(1, 9)})
    return out


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    D.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(e85.M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(e85.M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    bos, w0 = tok.bos_token_id, time.time()
    for text_index, (text, n) in enumerate(e85.TEXTS):
        t, cases, _ = e85.cases_of(text, n)
        frozen = np.load(EVID85 / f"{text}_bits.npz")
        assert np.array_equal(cases, frozen["cases"]), "these are not E85's cases"
        want = lambda i: t[int(cases[i, 0]) + int(cases[i, 1]) : int(cases[i, 0]) + int(cases[i, 1]) + J]
        seen = D / f"{text}_reproduced.json"
        if not seen.exists():
            check(t, cases, text_index)
            stats = statistics(t, cases)
            print(json.dumps(dict(text=text, units=stats)), flush=True)
            again = e85.score(model, bos, [e85.context(t, cases, i, "A", 0, text_index) for i in range(REPRODUCE)], [want(i) for i in range(REPRODUCE)])
            worst = float(np.abs(again - frozen["A_0"][:REPRODUCE]).max())
            if worst > TOLERANCE:
                raise SystemExit(f"{text}: condition A differs from E85's frozen bits by {worst} bits")
            seen.write_text(json.dumps(dict(cases=REPRODUCE, largest_difference_bits=worst, units=stats)) + "\n")
            print(json.dumps(dict(text=text, reproduced_A_on=REPRODUCE, largest_difference_bits=worst)), flush=True)
        for family in FAMILIES:
            for order in range(ORDERS):
                out = D / f"{text}_{family}_{order}.npy"
                if out.exists():
                    continue
                if time.time() - w0 > STOP_AFTER:
                    raise SystemExit("two hours: stopped, unfinished")
                c0 = time.process_time()
                inputs = [context(t, cases, i, family, order, text_index) for i in range(n)]
                bits = e85.score(model, bos, inputs, [want(i) for i in range(n)])
                np.save(out, bits)
                print(json.dumps(dict(text=text, condition=family, order=order, bits_per_token=round(float(bits.mean()), 4), cpu_seconds=round(time.process_time() - c0), wall_seconds=round(time.time() - w0))), flush=True)
    print("done", flush=True)


def on_the_curve(curve, length):
    """E87's share for whole runs at a length, linear in the logarithm of the length between its points."""
    xs = np.log2(np.array(sorted(curve)))
    ys = np.array([curve[k] for k in sorted(curve)])
    return float(np.interp(np.log2(length), xs, ys))


def assemble():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    R87 = json.loads((EVID87 / "result.json").read_text())
    res = dict(protocol="references/words_as_the_unit_protocol.md", seed=SEED, orders=ORDERS, segmenter="jieba 0.42.1, default dictionary and mode", targets_per_case=J, near_window=NEAR, texts={})
    for text_index, (text, n) in enumerate(e85.TEXTS):
        rng = np.random.default_rng([SEED, 1000 + text_index])
        frozen = np.load(EVID85 / f"{text}_bits.npz")
        got = {f: np.stack([np.load(D / f"{text}_{f}_{o}.npy") for o in range(ORDERS)]) for f in FAMILIES}
        a, n16, r16 = (frozen[k].astype(np.float64).mean(1) for k in ("A_0", "N16_0", "R16_0"))
        per = {f: e87.averaged(v) for f, v in got.items()}
        one = {f: v.mean(0).mean(1) for f, v in got.items()}
        seen = json.loads((D / f"{text}_reproduced.json").read_text())
        s87 = R87["texts"][text]["share_kept"]
        curve = {1: s87["S"]["share"], **{L: s87[f"P{L}"]["share"] for L in R87["lengths"]}}
        r = dict(cases=int(n), reproduced=dict(cases=seen["cases"], largest_difference_bits=seen["largest_difference_bits"]), units=seen["units"],
                 far_context_is_worth=e85.interval(n16 - a, rng),
                 bits_per_token=dict(A=float(a.mean()), N16=float(n16.mean()), R16=float(r16.mean()), **{k: float(v.mean()) for k, v in per.items()}),
                 bits_per_token_one_order={k: float(v.mean()) for k, v in one.items()},
                 share_kept={k: e85.share(n16, a, v, rng) for k, v in per.items()},
                 share_kept_one_order={k: e85.share(n16, a, v, rng) for k, v in one.items()},
                 share_kept_from_the_control={k: e85.share(r16, a, v, rng) for k, v in per.items()},
                 words_below_other_cuts_bits=e85.interval(per["WR"] - per["W"], rng),
                 clauses_below_other_cuts_bits=e85.interval(per["CR"] - per["C"], rng),
                 fixed_runs_at_the_mean_length=dict(W=on_the_curve(curve, seen["units"]["W"]["mean_tokens"]), C=on_the_curve(curve, min(seen["units"]["C"]["mean_tokens"], max(curve)))))
        res["texts"][text] = r
        EVID.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(EVID / f"{text}_bits.npz", cases=frozen["cases"], **{f"{f}_{o}": got[f][o].astype(np.float32) for f in FAMILIES for o in range(ORDERS)})
    own, wiki = res["texts"]["own"], res["texts"]["wikipedia"]
    S = {k: v["share"] for k, v in own["share_kept"].items()}
    Sw = {k: v["share"] for k, v in wiki["share_kept_from_the_control"].items()}
    d = own["words_below_other_cuts_bits"]
    res["predictions"] = {
        "1 cuts at word boundaries keep more (W - WR at least 0.10, the interval of the difference in bits above zero)": bool(S["W"] - S["WR"] >= 0.10 and d["low"] > 0),
        "2 a bag of words holds at least half (W at least 0.50)": bool(S["W"] >= 0.50),
        "3 random cuts behave as fixed cuts (WR within 0.08 of E87's curve at the mean length of W's units)": bool(abs(S["WR"] - own["fixed_runs_at_the_mean_length"]["W"]) <= 0.08),
        "4 clauses are nearly the passage (C at least 0.85 and C - CR at least 0.03)": bool(S["C"] >= 0.85 and S["C"] - S["CR"] >= 0.03),
        "5 the same on text the network never read (from the control, W - WR at least 0.10)": bool(Sw["W"] - Sw["WR"] >= 0.10),
    }
    res["predictions_held"] = int(sum(res["predictions"].values()))
    one = res["predictions"]["1 cuts at word boundaries keep more (W - WR at least 0.10, the interval of the difference in bits above zero)"]
    res["decision"] = dict(
        the_runs_that_matter_are_words=bool(one),
        the_word_is_not_the_unit=bool(S["W"] - S["WR"] < 0.05 and d["low"] <= 0),
        numbers_reported_without_a_statement_about_the_unit=bool(not one and not (S["W"] - S["WR"] < 0.05 and d["low"] <= 0)),
        random_cuts_are_a_fair_stand_in_for_fixed_cuts=bool(res["predictions"]["3 random cuts behave as fixed cuts (WR within 0.08 of E87's curve at the mean length of W's units)"]),
    )
    (EVID / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(predictions=res["predictions"], decision=res["decision"]), indent=1, ensure_ascii=False))
    for text, _ in e85.TEXTS:
        r = res["texts"][text]
        print(text, "share kept", {k: round(v["share"], 3) for k, v in r["share_kept"].items()}, "from the control", {k: round(v["share"], 3) for k, v in r["share_kept_from_the_control"].items()}, "fixed runs at the mean length", {k: round(v, 3) for k, v in r["fixed_runs_at_the_mean_length"].items()})


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
