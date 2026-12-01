"""E65 (references/view_mixer_at_scale_protocol.md, with its amendment): the view mixer over the whole of
MiniMind's pretraining text, in one pass and in file order, every sign predicted before it is learned from.

`run`: the character learner. Signs, code and settings are E64's for Chinese, built from the first 8,388,606
characters. At 2^20 ... 2^28 characters the state is saved, the held-back slice (test_own.txt) is read and the
state restored. When the pass reaches the slice it is read in place.
`tokens`: a second learner of the same kind whose signs are MiniMind's tokens reads the token stream of the same
text up to the end of the slice. On the slice it is joined to MiniMind token by token, with a share chosen on
the 262,144 characters before it. (A token cannot be given the character learner's bits: see the amendment.)

    python3 scripts/e65_view_mixer_at_scale.py run       the character pass; restart-safe (data/e65/state)
    python3 scripts/e65_view_mixer_at_scale.py tokens    the token pass; restart-safe (data/e65/token_state)
    python3 scripts/e65_view_mixer_at_scale.py           assemble references/evidence/e65_view_mixer_at_scale/result.json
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
FIRST, SLICE, BYTE, SAVE_EVERY = 8388606, 262145, 1_100_000_000, 1 << 26  # a state is 5 GB: saved every 67 million signs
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


def save(m, done, cpu, name="state"):
    """One copy only: the disk does not hold two. A marker stands while the files are written; a state with the marker is not used."""
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "saving").write_text("")
    m.save(d)
    (d / "progress.json").write_text(json.dumps(dict(done=int(done), cpu_seconds=cpu)) + "\n")
    (d / "saving").unlink()


def usable(name):
    d = WORK / name
    return (d / "progress.json").exists() and not (d / "saving").exists()


def run():
    info = prepare()
    T, a, b = info["characters"], info["slice_start"], info["slice_start"] + SLICE
    ids = np.asarray(np.memmap(WORK / "ids.raw", dtype=np.int64, mode="r+"))  # never written; the reader's code can also write
    bits = np.lib.format.open_memmap(WORK / "bits.npy", mode="r+" if (WORK / "bits.npy").exists() else "w+", dtype=np.float32, shape=(T,))
    curve = json.loads((WORK / "curve.json").read_text()) if (WORK / "curve.json").exists() else {}
    state = WORK / "state"
    if usable("state"):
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


def lines_before_the_slice(a):
    """The text fields in file order, line ends made one sign, up to the slice: (place in the stream, text with its line end)."""
    at = 0
    with open(M / "pretrain_t2t_mini.jsonl", "rb") as f:
        for raw in f:
            t = json.loads(raw)["text"].replace("\r\n", "\n").replace("\r", "\n") + "\n"
            yield at, t
            at += len(t)
            if at >= a:
                return


def prepare_tokens():
    """The token stream up to the end of the slice (kept on disk): each line's tokens, then the tokens of the 262,144
    characters before the slice and of the slice, each as MiniMind is given them."""
    meta = WORK / "tokens.json"
    if meta.exists():
        return json.loads(meta.read_text())
    from transformers import AutoTokenizer

    info = prepare()
    a = info["slice_start"]
    d0 = a - 262144
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    count, batch, last = 0, [], []
    with open(WORK / "tokens.raw", "wb") as out:
        def put(texts):
            nonlocal count
            for ids in tok(texts, add_special_tokens=False)["input_ids"]:
                np.asarray(ids, np.int64).tofile(out)
                count += len(ids)

        for at, t in lines_before_the_slice(a):
            if at + len(t) <= d0:
                batch.append(t)
                if len(batch) >= 2000:
                    put(batch)
                    batch = []
            else:
                last.append((at, t))
        if batch:
            put(batch)
        text = "".join(t for _, t in last)
        base = last[0][0]
        head, dev = text[: d0 - base], text[d0 - base : a - base]
        assert len(dev) == 262144 and base + len(text) == a
        if head:
            put([head])
        dev_start = count
        put([dev])
        slice_start = count
        put([(M / "test_own.txt").read_text(encoding="utf-8")])
    (WORK / "dev_text.txt").write_text(dev, encoding="utf-8", newline="")
    res = dict(tokens=int(count), dev_start=int(dev_start), slice_start=int(slice_start), line_end_token=int(tok("\n", add_special_tokens=False)["input_ids"][0]), signs=int(len(tok)))
    meta.write_text(json.dumps(res) + "\n")
    return res


def run_tokens():
    info = prepare_tokens()
    T = info["tokens"]
    ids = np.asarray(np.memmap(WORK / "tokens.raw", dtype=np.int64, mode="r+"))
    bits = np.lib.format.open_memmap(WORK / "token_bits.npy", mode="r+" if (WORK / "token_bits.npy").exists() else "w+", dtype=np.float32, shape=(T,))
    state = WORK / "token_state"
    if usable("token_state"):
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu = prog["done"], prog["cpu_seconds"]
    else:
        first = np.load(M / "train_tokens.npy").astype(np.int64)  # the tokens of the first 8,388,606 characters
        counts = np.bincount(first, minlength=info["signs"])
        S = e64.CHINESE
        m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, info["signs"])), mixer.views(**S["views"]), content=mixer.content_signs(counts), page_sign=info["line_end_token"], **S["model"])
        done, cpu = 0, 0.0
    for stop in sorted(set(list(range(SAVE_EVERY, T, SAVE_EVERY)) + [T])):
        if stop <= done:
            continue
        t0 = time.process_time()
        bits[done:stop] = m.read(ids, done, stop)
        cpu += time.process_time() - t0
        done = stop
        bits.flush()
        save(m, done, cpu, "token_state")
        print(json.dumps(dict(tokens_done=done, of=T, cpu_seconds=round(cpu), last_bits_per_token=float(bits[max(0, done - SAVE_EVERY) : done].mean()), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))), flush=True)
    (WORK / "token_finished.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)) + "\n")


def network(text, kept):
    """MiniMind's bits per token for a text (as in E64), kept on disk."""
    if kept.exists():
        return np.load(kept)["bits"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    bos, bits = tok.bos_token_id, np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0, len(ids), 512):
            piece = ids[s : s + 512]
            logp = torch.log_softmax(model(torch.tensor([[bos] + piece])).logits[0].double(), -1)
            bits[s : s + len(piece)] = -logp[torch.arange(len(piece)), torch.tensor(piece)].numpy() / math.log(2)
    np.savez_compressed(kept, bits=bits)
    return bits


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
    points = {int(k): float(charge(a, b, np.load(WORK / f"slice_after_2_{k}.npy")).sum() / SLICE) for k in curve}
    steps = {f"{k}_to_{k + 1}": points[k] - points[k + 1] for k in sorted(points) if k + 1 in points}
    e64r = json.loads((ROOT / "references/evidence/e64_view_mixer/result.json").read_text())["texts"]["mm"]
    e64u = json.loads((ROOT / "references/evidence/e64_view_mixer/unknown_characters.json").read_text())
    e64j = json.loads((ROOT / "references/evidence/e64_view_mixer/token_level_join.json").read_text())["test"]
    # the token learner and the join
    tk = json.loads((WORK / "tokens.json").read_text())
    tfin = json.loads((WORK / "token_finished.json").read_text())
    tb = np.load(WORK / "token_bits.npy", mmap_mode="r")
    dm, bm = np.asarray(tb[tk["dev_start"] : tk["slice_start"]], np.float64), np.asarray(tb[tk["slice_start"] : tk["tokens"]], np.float64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    dn = network((WORK / "dev_text.txt").read_text(encoding="utf-8"), WORK / "dev_network.npz")
    assert len(bn) == len(bm) and len(dn) == len(dm)
    join = lambda s, x, y: -np.log2(s * 2.0 ** (-x) + (1 - s) * 2.0 ** (-y))
    table = {str(s): float(join(s, dm, dn).sum() / 262144) for s in SHARES}
    share = min(SHARES, key=lambda s: table[str(s)])
    joined = join(share, bm, bn)
    net = float(bn.sum() / SLICE)
    gain64 = -e64j["registered_share"]["joined_minus_network"]["mean"]
    res = dict(protocol="references/view_mixer_at_scale_protocol.md", stream=info,
               slice=dict(characters=SLICE, read_after_characters=int(a), bits_per_character=float(here.sum() / SLICE), without_the_charge_for_unknown_characters=float(np.asarray(bits[a:b], np.float64).sum() / SLICE),
                          in_e64_after_two_percent=e64u["main_with_the_charge"]["mm"]),
               curve_on_the_slice={str(1 << k): v for k, v in sorted(points.items())}, fall_per_doubling=steps,
               running=dict(mean_bits_per_character_over_the_whole_pass=float(np.asarray(bits, np.float64).sum() / len(bits)), last_sixteenth=float(np.asarray(bits[-(len(bits) // 16) :], np.float64).mean())),
               token_learner=dict(tokens_read=tk["tokens"], bits_per_character_on_the_slice=float(bm.sum() / SLICE), in_e64_after_two_percent=e64j["learner_bits_per_character"],
                                  development=dict(network=float(dn.sum() / 262144), learner=float(dm.sum() / 262144), joined_by_share=table), cpu_seconds=tfin["cpu_seconds"], peak_gb=tfin["peak_gb"]),
               network=dict(network_bits_per_character=net, share_of_the_learner=share, joined_bits_per_character=float(joined.sum() / SLICE), better_of_the_two_at_each_token=float(np.minimum(bm, bn).sum() / SLICE),
                            share_of_tokens_where_the_learner_is_better=float((bm < bn).mean()), joined_minus_network=e64.interval(e64.blocks(joined - bn), e64.blocks(np.full(len(bn), SLICE / len(bn)))), gain_in_e64=gain64),
               cost=dict(cpu_seconds=fin["cpu_seconds"], peak_gb=fin["peak_gb"]))
    lo, hi = points.get(23), points.get(28)
    gain = net - res["network"]["joined_bits_per_character"]
    res["predictions"] = dict(more_text_keeps_paying=bool(lo is not None and hi is not None and lo - hi >= 0.5 and all(steps[f"{k}_to_{k + 1}"] >= 0.05 for k in range(23, 28))),
                              the_slice=bool(res["slice"]["bits_per_character"] <= 3.30), still_not_the_baseline=bool(res["slice"]["bits_per_character"] - net >= 0.4),
                              joined_better_than_before=bool(gain >= 0.10 and gain > gain64), cost=bool(fin["cpu_seconds"] < 6 * 3600 and fin["peak_gb"] < 10))
    p = res["predictions"]
    res["decisions"] = dict(one_pass_local_learning_keeps_improving_at_the_baselines_scale=bool(p["more_text_keeps_paying"] and p["the_slice"]), it_reaches_the_baselines_quality=bool(not p["still_not_the_baseline"]))
    np.savez_compressed(EVID / "slice.npz", character_learner_per_character=here.astype(np.float32), token_learner_per_token=bm, network_per_token=bn, joined_per_token=joined,
                        **{f"after_2_{k}": np.load(WORK / f"slice_after_2_{k}.npy") for k in curve})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "stream"}, indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    if len(sys.argv) > 1:
        run() if sys.argv[1] == "run" else run_tokens()
    else:
        assemble()
