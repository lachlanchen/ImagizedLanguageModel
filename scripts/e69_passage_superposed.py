"""E69 (references/passage_superposed_protocol.md): the meaning of a passage as the superposition of its signs.
Five arms, each reading the first 2^26 signs of a stream of MiniMind's pretraining text once (tokens: data/e65/tokens.raw;
characters: data/e65/ids.raw), with E64's settings for Chinese and tables of 2^22 cells a view (2^24 for the larger views):

    tok_plain   tok_bag   tok_both   chr_plain   chr_bag

    python3 -W ignore scripts/e69_passage_superposed.py <arm>   one arm (not run again once its bits are saved)
    python3 -W ignore scripts/e69_passage_superposed.py         assemble references/evidence/e69_passage_superposed/result.json
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e68_memory_used_better as e68  # noqa: E402

M, E65, WORK = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e69"
EVID = ROOT / "references/evidence/e69_passage_superposed"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
BAG = dict(bag=16, bag_bits=24, bag_passage=True)
ARMS = ("tok_plain", "tok_bag", "tok_both", "chr_plain", "chr_bag")


def stream(kind):
    """The first N signs, the signs from which the code is built, the number of signs and the line end."""
    if kind == "tok":
        info = json.loads((E65 / "tokens.json").read_text())
        ids = np.asarray(np.memmap(E65 / "tokens.raw", dtype=np.int64, mode="c")[:N])  # copy-on-write: writable for the library, nothing copied while it only reads
        return ids, np.load(M / "train_tokens.npy").astype(np.int64), info["signs"], info["line_end_token"]
    info = json.loads((E65 / "stream.json").read_text())
    ids = np.asarray(np.memmap(E65 / "ids.raw", dtype=np.int64, mode="c")[:N])
    vocab = ["<new>"] + sorted(set((M / "train.txt").read_text(encoding="utf-8")))
    return ids, ids[:8388606].copy(), info["signs"], vocab.index("\n")


def run(arm):
    assert arm in ARMS
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{arm}.npy"
    if out.exists():
        print(arm, "done already")
        return
    kind, what = arm.split("_")
    ids, first, n, line_end = stream(kind)
    counts = np.bincount(first, minlength=n)
    S = e64.CHINESE
    table = mixer.views(**S["views"])
    extra = {}
    if what in ("bag", "both"):
        extra.update(BAG)
    if what == "both":
        extra.update(compact=2, more_bits=e68.layout(table))
    t0 = time.process_time()
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n)), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS), **extra)
    got = np.zeros(N, np.float32)
    for a in range(0, N, STEP):
        got[a : a + STEP] = m.read(ids, a, a + STEP)
        print(json.dumps(dict(arm=arm, signs=a + STEP, last=round(float(got[a : a + STEP].mean()), 4), cpu_seconds=round(time.process_time() - t0))), flush=True)
    cpu = time.process_time() - t0
    np.save(WORK / f"{arm}.tmp.npy", got)
    (WORK / f"{arm}.tmp.npy").rename(out)
    (WORK / f"{arm}.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(m.start[-1]), bag_cells=int(len(m.bcell)))) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    bits = {a: np.load(WORK / f"{a}.npy").astype(np.float64)[FROM:] for a in ARMS}
    cost = {a: json.loads((WORK / f"{a}.json").read_text()) for a in ARMS}
    w = e64.blocks(np.ones(N - FROM))
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/passage_superposed_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, bag=BAG,
               arms={a: dict(bits_per_sign=float(bits[a].mean()), **cost[a]) for a in ARMS},
               differences=dict(tok_bag_minus_plain=diff("tok_bag", "tok_plain"), chr_bag_minus_plain=diff("chr_bag", "chr_plain"), tok_both_minus_plain=diff("tok_both", "tok_plain"),
                                tok_both_minus_bag=diff("tok_both", "tok_bag"),
                                tok_bag_minus_plain_third_quarter=diff("tok_bag", "tok_plain", 0, 1 << 24), tok_bag_minus_plain_last_quarter=diff("tok_bag", "tok_plain", 1 << 24, None)))
    res["by_block_of_2_22"] = {k: [float((bits[a][i : i + STEP] - bits[b][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for k, (a, b) in dict(tok_bag=("tok_bag", "tok_plain"), chr_bag=("chr_bag", "chr_plain"), tok_both=("tok_both", "tok_plain")).items()}
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(tokens=bool(D["tok_bag_minus_plain"]["mean"] <= -0.10 and D["tok_bag_minus_plain"]["hi"] < 0),
                              characters=bool(D["chr_bag_minus_plain"]["mean"] <= -0.03 and D["chr_bag_minus_plain"]["hi"] < 0),
                              with_the_memory_used_better=bool(D["tok_both_minus_plain"]["mean"] <= -0.30),
                              the_gain_does_not_fade=bool(-D["tok_bag_minus_plain_last_quarter"]["mean"] >= 0.8 * -D["tok_bag_minus_plain_third_quarter"]["mean"]),
                              cost=bool(A["tok_bag"]["cpu_seconds"] <= 1.35 * A["tok_plain"]["cpu_seconds"] and A["tok_both"]["cpu_seconds"] <= 1.35 * A["tok_plain"]["cpu_seconds"]
                                        and A["chr_bag"]["cpu_seconds"] <= 1.35 * A["chr_plain"]["cpu_seconds"]))
    p = res["predictions"]
    res["decisions"] = dict(the_superposition_becomes_part_of_the_settings_for_chinese=bool(p["tokens"] and p["characters"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
