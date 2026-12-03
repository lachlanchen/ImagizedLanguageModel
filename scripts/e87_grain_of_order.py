"""E87 (registered: references/grain_of_order_protocol.md): at what grain a past turns from a sequence into a bag.

E85's network, cases and targets. The far part of each passage (everything farther back than the sixteen tokens
before the first target) is cut into runs of L tokens counted back from the near window, and rearranged in one of
two ways:

    P_L   the runs whole, their order random          (order inside kept, order among destroyed)
    I_L   the runs in place, the order inside random  (order among kept, order inside destroyed)

for L = 2, 4, 8, 16, 32. P_8 is E85's condition P16 and is read from its frozen arrays, as are A, N16, S16 and R16.
E85's script is imported and not changed.

    python3 -W ignore scripts/e87_grain_of_order.py run      # every condition, resumable
    python3 -W ignore scripts/e87_grain_of_order.py          # assemble the frozen result
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e85_shuffled_far_context as e85  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/e87"
EVID, EVID85 = ROOT / "references/evidence/e87_grain_of_order", e85.EVID
SEED, ORDERS, LENGTHS = 87, 4, (2, 4, 8, 16, 32)
NEW = tuple(("P", L) for L in LENGTHS if L != e85.PIECE) + tuple(("I", L) for L in LENGTHS)
STOP_AFTER, REPRODUCE, TOLERANCE = 3 * 3600, 40, 0.001
J, NEAR = e85.J, e85.NEAR


def context(t, cases, i, family, L, order, text_index):
    """The tokens that stand before the scored targets of case i (without the start-of-text token)."""
    s, t0 = int(cases[i, 0]), int(cases[i, 1])
    line = t[s : s + t0 + J]
    tail, far = line[t0 - NEAR : t0 + J - 1], line[: t0 - NEAR]
    rng = np.random.default_rng([SEED, text_index, i, 0 if family == "P" else 1, L, order])
    runs = [far[max(0, c - L) : c] for c in range(len(far), 0, -L)]  # from the near window back; the passage's first run may be short
    if family == "P":
        return np.concatenate([runs[k] for k in rng.permutation(len(runs))] + [tail])
    return np.concatenate([rng.permutation(r) for r in reversed(runs)] + [tail])


def check_rearrangements():
    """Each family against what it claims, on made-up cases: the same tokens; P keeps every run whole; I moves no
    token out of its run."""
    rng = np.random.default_rng(0)
    for trial in range(200):
        t0 = int(rng.integers(e85.FIRST, e85.LAST - J))
        t = np.arange(1000, 1000 + t0 + J)  # all different, so a token names its place
        cases = np.array([[0, t0]])
        n_far = t0 - NEAR
        for L in LENGTHS:
            p = context(t, cases, 0, "P", L, trial % ORDERS, 0)
            q = context(t, cases, 0, "I", L, trial % ORDERS, 0)
            for x in (p, q):
                assert len(x) == t0 + J - 1 and np.array_equal(x[n_far:], t[n_far : t0 + J - 1]) and np.array_equal(np.sort(x[:n_far]), t[:n_far])
            run_of = lambda place: (n_far - 1 - place) // L  # runs are counted back from the near window
            assert np.array_equal(run_of(q[:n_far] - 1000), run_of(np.arange(n_far)))  # I: no token leaves its run
            came = p[:n_far] - 1000  # P: the place each token came from
            runs = run_of(came)
            edges = np.flatnonzero(np.diff(runs) != 0) + 1
            assert len(edges) + 1 == len(np.unique(runs)) == -(-n_far // L)  # every run stands in one piece
            inside = np.ones(n_far - 1, bool)
            inside[edges - 1] = False
            assert np.all(np.diff(came)[inside] == 1)  # and in the passage's order
            if L > 1 and n_far > 2 * L:
                assert not np.array_equal(q[:n_far], t[:n_far])  # something moved (a few whole runs may fall in the passage's order by chance)
    print("rearrangements checked on 200 made-up cases at five lengths", flush=True)


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    D.mkdir(parents=True, exist_ok=True)
    check_rearrangements()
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
            again = e85.score(model, bos, [e85.context(t, cases, i, "A", 0, text_index) for i in range(REPRODUCE)], [want(i) for i in range(REPRODUCE)])
            worst = float(np.abs(again - frozen["A_0"][:REPRODUCE]).max())
            if worst > TOLERANCE:
                raise SystemExit(f"{text}: condition A differs from E85's frozen bits by {worst} bits")
            seen.write_text(json.dumps(dict(cases=REPRODUCE, largest_difference_bits=worst)) + "\n")
            print(json.dumps(dict(text=text, reproduced_A_on=REPRODUCE, largest_difference_bits=worst)), flush=True)
        for family, L in NEW:
            for order in range(ORDERS):
                out = D / f"{text}_{family}{L}_{order}.npy"
                if out.exists():
                    continue
                if time.time() - w0 > STOP_AFTER:
                    raise SystemExit("three hours: stopped, unfinished")
                c0 = time.process_time()
                inputs = [context(t, cases, i, family, L, order, text_index) for i in range(n)]
                bits = e85.score(model, bos, inputs, [want(i) for i in range(n)])
                np.save(out, bits)
                print(json.dumps(dict(text=text, condition=f"{family}{L}", order=order, bits_per_token=round(float(bits.mean()), 4), cpu_seconds=round(time.process_time() - c0), wall_seconds=round(time.time() - w0))), flush=True)
    print("done", flush=True)


def averaged(stack):
    """Per-case bits of several orders averaged in probability (orders, cases, targets) -> (cases,)."""
    return (-np.log2(np.mean(2.0 ** -np.asarray(stack, np.float64), axis=0))).mean(1)


def assemble():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    res = dict(protocol="references/grain_of_order_protocol.md", seed=SEED, orders=ORDERS, lengths=list(LENGTHS), targets_per_case=J, near_window=NEAR, texts={})
    for text_index, (text, n) in enumerate(e85.TEXTS):
        rng = np.random.default_rng([SEED, 1000 + text_index])
        frozen = np.load(EVID85 / f"{text}_bits.npz")
        got = {("P", L): np.stack([np.load(D / f"{text}_{f}{L}_{o}.npy") for o in range(ORDERS)]) for f, L in NEW if f == "P"}
        got.update({("I", L): np.stack([np.load(D / f"{text}_I{L}_{o}.npy") for o in range(ORDERS)]) for L in LENGTHS})
        got[("P", e85.PIECE)] = np.stack([frozen[f"P16_{o}"] for o in range(ORDERS)]).astype(np.float64)
        shuffled = np.stack([frozen[f"S16_{o}"] for o in range(ORDERS)]).astype(np.float64)
        a, n16, r16 = (frozen[k].astype(np.float64).mean(1) for k in ("A_0", "N16_0", "R16_0"))
        per = {f"{f}{L}": averaged(v) for (f, L), v in got.items()}
        one = {f"{f}{L}": v.mean(0).mean(1) for (f, L), v in got.items()}
        per["S"], one["S"] = averaged(shuffled), shuffled.mean(0).mean(1)
        r = dict(cases=int(n), reproduced=json.loads((D / f"{text}_reproduced.json").read_text()), far_context_is_worth=e85.interval(n16 - a, rng),
                 bits_per_token=dict(A=float(a.mean()), N16=float(n16.mean()), R16=float(r16.mean()), **{k: float(v.mean()) for k, v in per.items()}),
                 bits_per_token_one_order={k: float(v.mean()) for k, v in one.items()},
                 share_kept={k: e85.share(n16, a, v, rng) for k, v in per.items()},
                 share_kept_one_order={k: e85.share(n16, a, v, rng) for k, v in one.items()},
                 share_kept_from_the_control={k: e85.share(r16, a, v, rng) for k, v in per.items()},
                 whole_runs_below_shuffled_runs={str(L): e85.interval(per[f"I{L}"] - per[f"P{L}"], rng) for L in LENGTHS})
        res["texts"][text] = r
        EVID.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(EVID / f"{text}_bits.npz", cases=frozen["cases"], **{f"{f}{L}_{o}": np.load(D / f"{text}_{f}{L}_{o}.npy").astype(np.float32) for f, L in NEW for o in range(ORDERS)})
    S = {k: v["share"] for k, v in res["texts"]["own"]["share_kept"].items()}
    P, I = [S[f"P{L}"] for L in LENGTHS], [S[f"I{L}"] for L in LENGTHS]
    res["predictions"] = {
        "1 longer whole runs keep more": bool(all(x < y for x, y in zip(P, P[1:]))),
        "2 longer shuffled runs keep less": bool(all(x > y for x, y in zip(I, I[1:]))),
        "3 short runs already carry much (P2 at least 0.40, P4 at least 0.60)": bool(S["P2"] >= 0.40 and S["P4"] >= 0.60),
        "4 at eight tokens the order inside is what is needed (I8 at most 0.50, P8 - I8 at least 0.30)": bool(S["I8"] <= 0.50 and S["P8"] - S["I8"] >= 0.30),
        "5 the crossing is between two and four tokens": bool(S["I2"] > S["P2"] and S["P4"] > S["I4"]),
        "6 a long run in random order is nearly the passage (P32 at least 0.90)": bool(S["P32"] >= 0.90),
    }
    res["predictions_held"] = int(sum(res["predictions"].values()))
    ahead = [L for L in LENGTHS if S[f"P{L}"] > S[f"I{L}"]]
    reach = [L for L in LENGTHS if S[f"P{L}"] >= 0.6]
    three, four = res["predictions"]["3 short runs already carry much (P2 at least 0.40, P4 at least 0.60)"], res["predictions"]["4 at eight tokens the order inside is what is needed (I8 at most 0.50, P8 - I8 at least 0.30)"]
    res["decision"] = dict(
        far_context_is_a_bag_of_short_runs_to_the_network=bool(three and four),
        order_among_runs_is_worth_more_than_order_inside=bool(S["I8"] >= S["P8"]),
        curves_reported_with_measured_values_only=bool(not (three and four) and S["I8"] < S["P8"]),
        shortest_length_at_which_whole_runs_keep_0p6=min(reach) if reach else None,
        whole_runs_first_ahead_of_shuffled_runs_at=min(ahead) if ahead else None,
    )
    (EVID / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(predictions=res["predictions"], decision=res["decision"]), indent=1, ensure_ascii=False))
    for text, _ in e85.TEXTS:
        r = res["texts"][text]
        print(text, "share kept", {k: round(v["share"], 3) for k, v in r["share_kept"].items()})


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else assemble()
