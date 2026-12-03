"""E86: a sum of images of short runs as the record of far context.

Protocol: references/far_runs_at_token_grain_protocol.md (registered before this file was written).

Two further arms of E84's network (scripts/gpu/far_records.py, used as it stands and not changed): the same
transformer with the same starting weights, the same slots, the same targets in the same order, the same steps,
schedule and evaluation. They differ from E84's arm N only in what they are given of the passage farther back than
the sixteen tokens before the target:

  P   a bag of runs: the passage is cut into runs of eight tokens counted from its start; every run that begins
      before the near window gives one image; the images are summed with equal weights (of unit length together,
      as arm B's) and added to the first slot
  PF  the same images in four sums that fade with the distance from the run's last far token to the near window
      (half-lives 8, 32, 128 tokens, and none), added to the first four slots

The image of a run: the eight token images of the run (a table of its own for the far part, which starts as arm B's
table), concatenated in order, through a linear map to twice the width, a GELU, and a linear map back to the width.
A run that the near window cuts gives the image of its tokens that stand before the window, the missing places
filled with one learned image.

Fixed here, before any run, where the protocol leaves a choice:

  * the far table starts with images of standard deviation 0.02, as arm B's; the concatenated run is read at a fixed
    gain of 50, so that it enters the first linear map at unit size and the GELU bends from the first step;
  * the first map starts normal with standard deviation 1/sqrt(8 x width), the second normal with standard deviation
    0.03/sqrt(2 x width), so that a run's image starts at about the size of a token's image (0.02); biases start at 0;
    both from a generator of their own (seed + 2), so nothing shared with E84's arms is drawn differently;
  * a fading weight is E84's weight at the run's last far token; the weights of a target's runs are then scaled to
    unit length, as E84 scales the weights of a target's far tokens.

  python3 scripts/gpu/far_runs.py --check                                    (no data needed; a minute on a processor)
  python3 scripts/gpu/far_runs.py --data runs/e66b_B/data --tokenizer ./tok --arm P --out runs/e86/P
  python3 scripts/gpu/far_runs.py --data runs/e66b_B/data --tokenizer ./tok --arm PF --out runs/e86/PF
  python3 scripts/gpu/far_runs.py --assemble runs/e86 --e84 runs/e84 --out references/evidence/e86_far_runs

An arm resumes from its checkpoint and refuses to run when its result exists. The assembly reads E84's arms N, A, B
and F as E84 left them and refuses to go on if their places or settings differ from this test's.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_records as fr  # noqa: E402

PROTOCOL = "references/far_runs_at_token_grain_protocol.md"
ARMS = ("P", "PF")
RUN = 8
RUNS = -(-fr.FAR // RUN)  # 62 runs hold the 495 far tokens
GAIN = 50.0
E84_BUILD = fr.build


def run_tokens(far, count, pad):
    """The far tokens of each target laid out from the start of its passage: (n, RUNS * RUN), run r in columns
    8r to 8r + 7, places the passage does not fill before the near window holding `pad`.
    far (n, FAR): the far tokens, the passage's own in the last `count` columns."""
    import torch

    n = far.shape[0]
    p = torch.arange(RUNS * RUN, device=far.device).unsqueeze(0).expand(n, -1)
    col = (fr.FAR - count).unsqueeze(1) + p
    tok = far.gather(1, col.clamp(max=fr.FAR - 1))
    return torch.where(p < count.unsqueeze(1), tok, torch.full_like(tok, pad))


def run_weights(weights, count):
    """For each of E84's four half-lives, the weight of every run of each target, (n, RUNS): E84's weight at the
    run's last far token, nothing for a run that does not exist, the whole scaled to unit length."""
    import torch

    n = count.shape[0]
    first = torch.arange(RUNS, device=count.device).unsqueeze(0).expand(n, -1) * RUN
    exists = first < count.unsqueeze(1)
    last = torch.minimum(first + RUN - 1, (count - 1).clamp(min=0).unsqueeze(1))  # the run's last far token, from the passage's start
    col = ((fr.FAR - count).unsqueeze(1) + last).clamp(max=fr.FAR - 1)
    out = []
    for w in weights:
        v = torch.where(exists, w.gather(1, col).double(), torch.zeros((), dtype=torch.float64, device=w.device))
        out.append((v / v.pow(2).sum(1, keepdim=True).sqrt().clamp(min=1e-12)).float())
    return out


def build(a, vocab):
    """E84's network for an arm without a record of its own (arm N's starting weights), with the record of runs."""
    import torch
    from torch import nn

    base = E84_BUILD(a, vocab)
    assert base.far is None and base.pointer_kind is None

    class Runs(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            g = torch.Generator().manual_seed(a.seed + 1)
            torch.randn(fr.SLOTS, a.hidden, generator=g)  # the draws E84 spends on the slots, so that the far table starts as arm B's
            self.far = nn.Embedding(vocab + 1, a.hidden)  # the last row is the image that fills a run the near window cuts
            self.inn, self.out = nn.Linear(RUN * a.hidden, 2 * a.hidden), nn.Linear(2 * a.hidden, a.hidden)
            g2 = torch.Generator().manual_seed(a.seed + 2)
            with torch.no_grad():
                self.far.weight[:vocab].copy_(torch.randn(vocab, a.hidden, generator=g) * 0.02)
                self.far.weight[vocab].copy_(torch.randn(a.hidden, generator=g2) * 0.02)
                self.inn.weight.copy_(torch.randn(2 * a.hidden, RUN * a.hidden, generator=g2) / (RUN * a.hidden) ** 0.5)
                self.out.weight.copy_(torch.randn(a.hidden, 2 * a.hidden, generator=g2) * 0.03 / (2 * a.hidden) ** 0.5)
                self.inn.bias.zero_()
                self.out.bias.zero_()

        def images(self, tok):
            """tok (n, RUNS * RUN) -> the image of every run, (n, RUNS, width)."""
            x = self.far(tok).reshape(tok.shape[0], RUNS, RUN * a.hidden)
            return self.out(nn.functional.gelu(nn.functional.linear(x, self.inn.weight) * GAIN + self.inn.bias))  # the run read at the gain

        def record(self, far, weights):
            """What is added to the slots: one sum for arm P (equal weights), four for arm PF (E84's half-lives)."""
            count = (weights[3] > 0).sum(1)  # how many far tokens the target's passage has
            img = self.images(run_tokens(far, count, vocab)).float()
            rw = run_weights(weights, count)
            return [(rw[k].unsqueeze(-1) * img).sum(1) for k in ((3,) if a.arm == "P" else range(4))]

        def from_windows(self, near, far, weights, pointers):
            n = near.shape[0]
            emb = self.base.lm.get_input_embeddings()
            slots = [self.base.slots[k].expand(n, -1) for k in range(fr.SLOTS)]
            for k, s in enumerate(self.record(far, weights)):
                slots[k] = slots[k] + s
            x = torch.cat([torch.stack(slots, 1).to(emb.weight.dtype), emb(near)], 1)
            return self.base.head(self.base.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1])

    return Runs()


def stamp(out):
    """An arm's result is written by E84's loop; name this test's protocol and this file in it."""
    path = Path(out) / "result.json"
    res = json.loads(path.read_text())
    if res.get("protocol") == PROTOCOL:
        return False
    res.update(protocol=PROTOCOL, e84_script_sha256=res["script_sha256"], script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               record=dict(run=RUN, runs=RUNS, gain=GAIN, first_map="normal, sd 1/sqrt(8 x width)", second_map="normal, sd 0.03/sqrt(2 x width)", far_table="arm B's start; one more image for the cut run"))
    path.write_text(json.dumps(res, indent=1) + "\n")
    return True


def run(a):
    out = Path(a.out)
    if (out / "result.json").exists():
        if stamp(out):
            print("the arm had finished; its result now names this test")
            return
        raise SystemExit(f"{out / 'result.json'} exists: this arm is done")
    fr.build = build
    fr.run(a)
    stamp(out)


def check(a):
    """What can be checked without data or a card: the shared parts start as E84's, the runs are laid out as a loop
    lays them out, a run is the same run for every target of its passage, P does not know the order of the runs
    and PF does."""
    import torch

    torch.set_num_threads(1)
    vocab, rng = 300, np.random.default_rng(0)
    small = argparse.Namespace(hidden=32, layers=1, heads=4, kv_heads=2, seed=0, arm="N")
    nets = {}
    for arm in ("N", "B", "P", "PF"):
        small.arm = arm
        torch.manual_seed(small.seed)
        nets[arm] = (E84_BUILD if arm in ("N", "B") else build)(argparse.Namespace(**vars(small)), vocab).eval()
    for arm in ARMS:
        for (k, v), (k2, v2) in zip(nets["N"].state_dict().items(), nets[arm].base.state_dict().items()):
            assert k == k2 and torch.equal(v, v2), (arm, k)
        assert torch.equal(nets[arm].far.weight[:vocab], nets["B"].far.weight), arm
    print("the transformer and the slots start as arm N's, the far table as arm B's")

    # a passage of 520 tokens and targets at many places in it, against a loop
    line = rng.integers(0, vocab - 1, 520)
    tokens = np.concatenate([[vocab - 1], line, [vocab - 1], rng.integers(0, vocab - 1, 40)]).astype(np.int64)  # vocab - 1 ends a line
    place = fr.place_in_line(tokens, vocab - 1)
    places = [16, 17, 23, 24, 25, 31, 32, 40, 100, 257, 503, 504, 510, 511]
    targets = np.array([1 + p for p in places])
    assert np.array_equal(place[targets], places)
    near, far, far_ok, pointers = fr.windows(tokens, place, targets)
    w = [torch.from_numpy(x) for x in fr.far_weights(far_ok)]
    count = (w[3] > 0).sum(1)
    assert np.array_equal(count.numpy(), np.array(places) - fr.NEAR)
    tok = run_tokens(torch.from_numpy(far), count, vocab).numpy()
    rw = [x.numpy() for x in run_weights(w, count)]
    for i, p in enumerate(places):
        n_far = p - fr.NEAR
        want = np.full(RUNS * RUN, vocab)
        want[:n_far] = line[:n_far]
        assert np.array_equal(tok[i], want), p
        n_runs = -(-n_far // RUN)
        for k, h in enumerate(fr.HALF_LIVES):
            v = np.zeros(RUNS)
            for r in range(n_runs):
                d = (n_far - 1) - min(RUN * r + RUN - 1, n_far - 1)
                v[r] = 1.0 if h == 0 else 2.0 ** (-d / h)
            if n_runs:
                v /= np.sqrt((v * v).sum())
            assert np.allclose(rw[k][i], v, atol=1e-6), (p, h)
    full = min(places[-2] - fr.NEAR, places[-1] - fr.NEAR) // RUN
    assert np.array_equal(tok[-2, : full * RUN], tok[-1, : full * RUN])
    print(f"runs and their weights agree with a loop at {len(places)} places; a run is the same run for every target")

    # exchange two whole runs of the far part: P's reply must not change, PF's must
    i = places.index(504)  # 488 far tokens: 61 whole runs
    far2 = far[i : i + 1].copy()
    lo = fr.FAR - 488
    x, y = lo + 55 * RUN, lo + 60 * RUN  # the last run before the near window and one five runs before it
    far2[0, x : x + RUN], far2[0, y : y + RUN] = far[i, y : y + RUN], far[i, x : x + RUN]
    far3 = far[i : i + 1].copy()
    far3[0, y], far3[0, y + 1] = far[i, y + 1], far[i, y]  # two tokens inside one run
    one = lambda x: torch.from_numpy(x[i : i + 1])
    wi = [x[i : i + 1] for x in w]
    with torch.no_grad():
        for arm in ARMS:
            r0, r1, r2 = (torch.stack(nets[arm].record(torch.from_numpy(f), wi)) for f in (far[i : i + 1], far2, far3))
            size = float(r0.abs().max())
            runs, inside = float((r0 - r1).abs().max()) / size, float((r0 - r2).abs().max()) / size
            assert (runs < 1e-5) if arm == "P" else (runs > 1e-2), (arm, runs)
            assert inside > 1e-3, (arm, inside)
            l0, l1 = (nets[arm].from_windows(one(near), torch.from_numpy(f), wi, one(pointers)) for f in (far[i : i + 1], far2))
            assert arm == "PF" or float((l0 - l1).abs().max()) < 1e-5
            print(f"arm {arm}: exchanging two runs changes the record by {runs:.1e} of its size, exchanging two tokens inside a run by {inside:.1e}")
        img = nets["P"].images(run_tokens(one(far), count[i : i + 1], vocab))
        print(f"a run's image starts with standard deviation {float(img[0, :61].std()):.4f} (a token's image: 0.02)")
    print("checks passed")


def assemble(a):
    root, e84, out = Path(a.assemble), Path(a.e84), Path(a.out)
    if (out / "result.json").exists():
        raise SystemExit("Frozen result present")
    names = ("N", "A", "B", "F") + ARMS
    where = {k: (root if k in ARMS else e84) / k for k in names}
    arms = {k: json.loads((where[k] / "result.json").read_text()) for k in names}
    for k in ARMS:
        assert arms[k]["protocol"] == PROTOCOL and arms[k]["arm"] == k, k
    same = ("hidden", "layers", "heads", "kv_heads", "steps", "lines", "per_line", "lr", "warmup", "eval_at", "seed", "train_tokens", "line_end", "vocab")
    for k in names:
        differ = [s for s in same if arms[k]["settings"][s] != arms["N"]["settings"][s]]
        if differ or arms[k]["data_manifest"] != arms["N"]["data_manifest"]:
            raise SystemExit(f"arm {k} was not run as E84's arm N was: {differ or 'another data directory'}")
    places = {k: np.load(where[k] / "evals" / "places.npz") for k in names}
    for k in names:
        assert np.array_equal(places[k]["at"], places["N"]["at"]), k
    P = places["N"]
    part, line, place = P["part"], P["line"], P["place"]
    steps = sorted({int(s) for s in arms["N"]["evaluations"]})
    final = max(steps)
    bits = {k: {s: np.load(where[k] / "evals" / f"bits_{s}.npy").astype(np.float64) for s in steps} for k in names}

    def table(select, s):
        return {k: float(bits[k][s][select].mean()) for k in names}

    def shares(select, s, resamples=1000, seed=0):
        """The share of (N - A) each record recovers, with intervals by resampling passages."""
        ids, inverse = np.unique(line[select], return_inverse=True)
        sums = {k: np.bincount(inverse, bits[k][s][select], len(ids)) for k in names}
        count = np.bincount(inverse, minlength=len(ids)).astype(np.float64)

        def of(w):
            n = (w * count).sum()
            m = {k: (w * sums[k]).sum() / n for k in names}
            worth = m["N"] - m["A"]
            sh = {k: (m["N"] - m[k]) / worth for k in ("B", "F", "P", "PF")}
            return dict(far_context_is_worth=worth, **{f"share_{k}": v for k, v in sh.items()}, P_above_B=sh["P"] - sh["B"], PF_above_F=sh["PF"] - sh["F"], PF_above_P=sh["PF"] - sh["P"])

        point = of(np.ones(len(ids)))
        rng = np.random.default_rng(seed)
        draws = [of(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(np.float64)) for _ in range(resamples)]
        return {q: dict(value=float(point[q]), low=float(np.percentile([d[q] for d in draws], 2.5)), high=float(np.percentile([d[q] for d in draws], 97.5))) for q in point}

    res = dict(protocol=PROTOCOL, steps=steps, passages=dict(development=int(len(np.unique(line[part == 0]))), test=int(len(np.unique(line[part == 1])))),
               places=dict(development=int((part == 0).sum()), test=int((part == 1).sum())), parameters={k: arms[k]["parameters"] for k in names},
               trained_seconds={k: arms[k]["trained_seconds"] for k in names}, scripts={k: arms[k]["script_sha256"] for k in names},
               e84_script={k: arms[k]["e84_script_sha256"] for k in ARMS}, record=arms["P"]["record"], settings=arms["N"]["settings"], bits={}, shares={}, by_place={})
    for name, p in (("development", 0), ("test", 1)):
        res["bits"][name] = {str(s): table(part == p, s) for s in steps}
        res["shares"][name] = {str(s): shares(part == p, s) for s in steps}
        res["by_place"][name] = {f"{lo}-{hi}": dict(places=int(((part == p) & (place >= lo) & (place <= hi)).sum()), bits=table((part == p) & (place >= lo) & (place <= hi), final),
                                                    shares=shares((part == p) & (place >= lo) & (place <= hi), final)) for lo, hi in fr.BINS}
    S, deep = res["shares"]["test"][str(final)], res["by_place"]["test"]["128-511"]["shares"]
    res["predictions"] = dict(
        a_bag_of_runs_beats_a_bag_of_tokens_by_0p15=bool(S["P_above_B"]["value"] >= 0.15),
        a_bag_of_runs_holds_half=bool(S["share_P"]["value"] >= 0.5),
        fading_sums_of_runs_beat_fading_sums_of_tokens_by_0p10=bool(S["PF_above_F"]["value"] >= 0.10),
        fading_sums_of_runs_hold_most=bool(S["share_PF"]["value"] >= 0.7 and deep["share_PF"]["value"] >= 0.6),
    )
    most, nothing = res["predictions"]["fading_sums_of_runs_hold_most"], bool(S["PF_above_F"]["value"] < 0.05)
    res["decisions"] = dict(sums_of_run_images_carry_most_of_what_attention_is_worth=most, runs_add_nothing_to_single_tokens=nothing, shares_reported_only=bool(not most and not nothing))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(bits=res["bits"]["test"][str(final)], shares={k: round(v["value"], 3) for k, v in S.items()}, predictions=res["predictions"], decisions=res["decisions"]), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="the checks that need no data")
    ap.add_argument("--assemble", default="", help="the directory holding arms P and PF; with --e84, writes result.json into --out")
    ap.add_argument("--e84", default="", help="the directory holding E84's arms")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--data", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--out", default="")
    # E84's settings, unchanged; smaller values exist for a smoke test only and are recorded in the result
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
    ap.add_argument("--train-tokens", type=int, default=0)
    ap.add_argument("--line-end", type=int, default=-1)
    ap.add_argument("--vocab", type=int, default=0)
    a = ap.parse_args()
    if a.check:
        check(a)
    elif a.assemble:
        if not a.e84 or not a.out:
            raise SystemExit("--e84 and --out are needed")
        assemble(a)
    else:
        if not a.arm or not a.data or not a.out:
            raise SystemExit("--arm, --data and --out are needed")
        run(a)


if __name__ == "__main__":
    main()
