"""E65 (references/view_mixer_at_scale_protocol.md): the view mixer over the whole of MiniMind's pretraining
text, in one pass and in file order, every character predicted before it is learned from. Signs, code and
settings are E64's for Chinese, built from the first 8,388,606 characters. At 2^20 ... 2^28 characters the
state is saved, the held-back slice (test_own.txt) is read and the state restored. When the pass reaches the
slice it is read in place. On the slice the learner is joined to MiniMind with a share chosen on the 262,144
characters before it.

    python3 scripts/e65_view_mixer_at_scale.py run     the pass; restart-safe (resumes from data/e65/state)
    python3 scripts/e65_view_mixer_at_scale.py         assemble references/evidence/e65_view_mixer_at_scale/result.json
"""

import gc
import json
import math
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

M = ROOT / "data/minimind"
WORK = ROOT / "data/e65"
EVID = ROOT / "references/evidence/e65_view_mixer_at_scale"
FIRST, SLICE, BYTE, SAVE_EVERY = 8388606, 262145, 1_100_000_000, 1 << 24
POWERS = tuple(range(20, 29))
UNKNOWN = math.log2(1114112)
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def prepare():
    """The stream as sign numbers (kept on disk), the place of the slice in it, and the vocabulary of the first part."""
    meta = WORK / "stream.json"
    if meta.exists():
        return json.loads(meta.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    first = (M / "train.txt").read_text(encoding="utf-8")
    held = (M / "test_own.txt").read_text(encoding="utf-8")
    vocab = ["<new>"] + sorted(set(first))
    points = np.array([ord(c) for c in vocab[1:]], np.int64)

    def signs(text):
        code = np.frombuffer(text.encode("utf-32-le"), np.uint32).astype(np.int64)
        where = np.searchsorted(points, code)
        where[where == len(points)] = 0
        return np.where(points[where] == code, where + 1, 0)

    at, start, seen, batch, unknown = 0, None, 0, [], 0
    with open(M / "pretrain_t2t_mini.jsonl", "rb") as f, open(WORK / "ids.raw", "wb") as out:
        def flush():
            nonlocal unknown
            got = signs("".join(batch))
            unknown += int((got == 0).sum())
            got.tofile(out)
            batch.clear()

        for raw in f:
            t = json.loads(raw)["text"].replace("\r\n", "\n").replace("\r", "\n")  # line ends of every kind are one sign
            if start is None and seen >= BYTE:
                start = at  # the first whole line after the byte: where test_own.txt begins
            batch.append(t + "\n")
            at += len(t) + 1
            seen += len(raw)
            if len(batch) >= 20000:
                flush()
        flush()
    total = at - 1  # the texts are joined by line ends: no line end after the last
    with open(WORK / "ids.raw", "r+b") as out:
        out.truncate(total * 8)
    ids = np.memmap(WORK / "ids.raw", dtype=np.int64, mode="r")
    assert np.array_equal(ids[:FIRST], signs(first)) and len(first) == FIRST, "the stream does not begin with E64's training text"
    assert np.array_equal(ids[start : start + SLICE], signs(held)), "the slice is not where it should be"
    info = dict(characters=int(total), slice_start=int(start), signs=len(vocab), unknown_characters=int(unknown), unknown_in_slice=int((ids[start : start + SLICE] == 0).sum()))
    meta.write_text(json.dumps(info) + "\n")
    return info


def new_model(ids):
    first = np.asarray(ids[:FIRST])
    n = int(json.loads((WORK / "stream.json").read_text())["signs"])
    counts = np.bincount(first, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n))
    S = e64.CHINESE
    vocab = ["<new>"] + sorted(set((M / "train.txt").read_text(encoding="utf-8")))
    return mixer.Mixer(tree, mixer.views(**S["views"]), content=mixer.content_signs(counts), page_sign=vocab.index("\n"), **S["model"])


def save(m, done, cpu):
    tmp = WORK / "state_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    m.save(tmp)
    (tmp / "progress.json").write_text(json.dumps(dict(done=int(done), cpu_seconds=cpu)) + "\n")
    old = WORK / "state"
    if old.exists():
        shutil.rmtree(old)
    tmp.rename(old)


def run():
    info = prepare()
    T, a, b = info["characters"], info["slice_start"], info["slice_start"] + SLICE
    ids = np.asarray(np.memmap(WORK / "ids.raw", dtype=np.int64, mode="r+"))  # never written; the reader's code can also write
    bits = np.lib.format.open_memmap(WORK / "bits.npy", mode="r+" if (WORK / "bits.npy").exists() else "w+", dtype=np.float32, shape=(T,))
    curve = json.loads((WORK / "curve.json").read_text()) if (WORK / "curve.json").exists() else {}
    state = WORK / "state"
    if state.exists():
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu = prog["done"], prog["cpu_seconds"]
    else:
        m, done, cpu = new_model(ids), 0, 0.0
    stops = sorted(set([1 << k for k in POWERS if (1 << k) < a] + list(range(SAVE_EVERY, T, SAVE_EVERY)) + [T]))
    for stop in stops:
        if stop <= done:
            continue
        t0 = time.process_time()
        bits[done:stop] = m.read(ids, done, stop)
        cpu += time.process_time() - t0
        done = stop
        bits.flush()
        save(m, done, cpu)
        k = int(math.log2(done)) if done & (done - 1) == 0 else None
        if k in POWERS and str(k) not in curve:  # read the slice, then forget it
            m.si[1] = 0
            got = m.read(ids, a, b)
            np.save(WORK / f"slice_after_2_{k}.npy", got.astype(np.float32))
            curve[str(k)] = float(got.sum() / SLICE)
            (WORK / "curve.json").write_text(json.dumps(curve) + "\n")
            del m
            gc.collect()
            m = mixer.Mixer.load(state)
        print(json.dumps(dict(done=done, of=T, cpu_seconds=round(cpu), last_bits=float(bits[max(0, done - SAVE_EVERY) : done].mean()), curve=curve, peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
    (WORK / "finished.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)) + "\n")


def tokens_of(off, n_chars, char_bits):
    """The learner's bits for each of the network's tokens: a character belongs to the token that covers it, or to the one after."""
    owner = np.full(n_chars, -1, np.int64)
    for k, (x, y) in enumerate(off):
        owner[x:y] = k
    for i in range(n_chars - 2, -1, -1):
        if owner[i] < 0:
            owner[i] = owner[i + 1]
    owner[owner < 0] = len(off) - 1
    return np.bincount(owner, weights=char_bits, minlength=len(off)), np.bincount(owner, minlength=len(off)).astype(np.float64)


def network(text, kept):
    """MiniMind's bits per token for a text (as in E64), kept on disk."""
    if kept.exists():
        z = np.load(kept)
        return z["off"], z["bits"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], np.asarray(enc["offset_mapping"])
    bos, bits = tok.bos_token_id, np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0, len(ids), 512):
            piece = ids[s : s + 512]
            logp = torch.log_softmax(model(torch.tensor([[bos] + piece])).logits[0].double(), -1)
            bits[s : s + len(piece)] = -logp[torch.arange(len(piece)), torch.tensor(piece)].numpy() / math.log(2)
    np.savez_compressed(kept, off=off, bits=bits)
    return off, bits


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    info = json.loads((WORK / "stream.json").read_text())
    fin = json.loads((WORK / "finished.json").read_text())
    curve = json.loads((WORK / "curve.json").read_text())
    a, b = info["slice_start"], info["slice_start"] + SLICE
    ids = np.memmap(WORK / "ids.raw", dtype=np.int64, mode="r")
    bits = np.load(WORK / "bits.npy", mmap_mode="r")
    charge = lambda lo, hi, got: np.asarray(got, np.float64) + UNKNOWN * (np.asarray(ids[lo:hi]) == 0)
    here = charge(a, b, bits[a:b])
    before = charge(a - 262144, a, bits[a - 262144 : a])
    points = {int(k): float(charge(a, b, np.load(WORK / f"slice_after_2_{k}.npy")).sum() / SLICE) for k in curve}
    steps = {f"{k}_to_{k + 1}": points[k] - points[k + 1] for k in sorted(points) if k + 1 in points}
    held = (M / "test_own.txt").read_text(encoding="utf-8")
    off, bn = network(held, ROOT / "data/e64/mm_network.npz")
    bm, chars = tokens_of(off, SLICE, here)
    lines = []
    with open(M / "pretrain_t2t_mini.jsonl", "rb") as f:  # the text before the slice, for choosing the share
        at = 0
        for raw in f:
            t = json.loads(raw)["text"].replace("\r\n", "\n").replace("\r", "\n")
            if at + len(t) + 1 > a - 262144:
                lines.append((at, t))
            at += len(t) + 1
            if at >= a:
                break
    dev = "\n".join(t for _, t in lines) + "\n"
    dev = dev[a - 262144 - lines[0][0] :][:262144]
    assert len(dev) == 262144
    doff, dn = network(dev, WORK / "dev_network.npz")
    dm, dchars = tokens_of(doff, 262144, before)
    join = lambda s, x, y: -np.log2(s * 2.0 ** (-x) + (1 - s) * 2.0 ** (-y))
    table = {str(s): float(join(s, dm, dn).sum() / dchars.sum()) for s in SHARES}
    share = min(SHARES, key=lambda s: table[str(s)])
    joined = join(share, bm, bn)
    total = float(chars.sum())
    e64r = json.loads((ROOT / "references/evidence/e64_view_mixer/result.json").read_text())["texts"]["mm"]
    gain64 = e64r["network"]["network_bits_per_character"] - e64r["network"]["joined_bits_per_character"]
    net = float(bn.sum() / total)
    res = dict(protocol="references/view_mixer_at_scale_protocol.md", stream=info, slice=dict(characters=SLICE, read_after_characters=int(a), bits_per_character=float(here.sum() / SLICE), without_the_charge_for_unknown_characters=float(np.asarray(bits[a:b], np.float64).sum() / SLICE),
                                                                                             in_e64_after_two_percent=e64r["arms"]["main"]["bits_per_character"]),
               curve_on_the_slice={str(1 << k): v for k, v in sorted(points.items())}, fall_per_doubling=steps,
               running=dict(mean_bits_per_character_over_the_whole_pass=float(np.asarray(bits, np.float64).sum() / len(bits)), last_sixteenth=float(np.asarray(bits[-(len(bits) // 16) :], np.float64).mean())),
               network=dict(network_bits_per_character=net, learner_bits_per_character=float(bm.sum() / total), share_of_the_learner=share, shares_tried_on_the_text_before_the_slice=table,
                            development=dict(network=float(dn.sum() / dchars.sum()), learner=float(dm.sum() / dchars.sum())),
                            joined_bits_per_character=float(joined.sum() / total), better_of_the_two_at_each_token=float(np.minimum(bm, bn).sum() / total), share_of_tokens_where_the_learner_is_better=float((bm < bn).mean()),
                            joined_minus_network=e64.interval(e64.blocks(joined - bn), e64.blocks(chars)), gain_in_e64=gain64),
               cost=dict(cpu_seconds=fin["cpu_seconds"], peak_gb=fin["peak_gb"]))
    lo, hi = points.get(23), points.get(28)
    res["predictions"] = dict(more_text_keeps_paying=bool(lo is not None and hi is not None and lo - hi >= 0.5 and all(steps[f"{k}_to_{k + 1}"] >= 0.05 for k in range(23, 28))),
                              the_slice=bool(res["slice"]["bits_per_character"] <= 3.30), still_not_the_baseline=bool(res["slice"]["bits_per_character"] - net >= 0.4),
                              joined_better_than_before=bool(net - res["network"]["joined_bits_per_character"] >= 0.20 and net - res["network"]["joined_bits_per_character"] > gain64),
                              cost=bool(fin["cpu_seconds"] < 6 * 3600 and fin["peak_gb"] < 10))
    p = res["predictions"]
    res["decisions"] = dict(one_pass_local_learning_keeps_improving_at_the_baselines_scale=bool(p["more_text_keeps_paying"] and p["the_slice"]), it_reaches_the_baselines_quality=bool(not p["still_not_the_baseline"]))
    np.savez_compressed(EVID / "slice.npz", learner_per_character=here.astype(np.float32), learner_per_token=bm, network_per_token=bn, joined_per_token=joined, characters_per_token=chars,
                        **{f"after_2_{k}": np.load(WORK / f"slice_after_2_{k}.npy") for k in curve})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "stream"}, indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run() if len(sys.argv) > 1 else assemble()
