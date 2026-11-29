"""E10 (references/ptlm_memory_scaling_protocol.md): a 3.7x larger count memory.

Memory books: M, every other pinned-shard book outside H and T, and every book
of LAMBADA train-00001-of-00002 whose text hash differs from all H and T books.
Existing vocabulary ids are kept; new run types are appended with letters,
lengths and the frozen spelling route's log-probabilities. idf is recomputed
over the new memory books. The memory is built as v3p's (KN order 4, d = 0.75,
E6 count-1 cutoff at orders 4 and 3).
Writes data/ptlm/*_x.* and references/evidence/ptlm_v3x/data.json.
"""

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.visual_lm.ptlm_memory import LETTERS, RunMemory, scan_text  # noqa: E402

WORK = ROOT / "data/ptlm"
EVID = ROOT / "references/evidence/ptlm_v3x"
SHARD0 = ROOT / "data/raw/passage-pointer/lambada-train.parquet"
SHARD1 = ROOT / "data/raw/passage-pointer/lambada-train-00001.parquet"
SHARD1_HASH = "0020cbca4fab7f06fed1de00118fde1ed99c9619988f066d971c57d9d9572e5e"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def texts(path):
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["text"]):
        out.extend(v["text"] for v in batch.to_pylist())
    return out


def main():
    t0 = time.time()
    if sha_file(SHARD1) != SHARD1_HASH:
        raise SystemExit("second shard hash mismatch")
    receipt = json.loads((ROOT / "references/evidence/ptlm_v1/data.json").read_text())
    held = {b["index"] for b in receipt["books"]["held"]}
    tilt = {b["index"] for b in receipt["books"]["tilt"]}
    protected = {b["sha"] for b in receipt["books"]["held"] + receipt["books"]["tilt"]}
    t_a, t_b = texts(SHARD0), texts(SHARD1)
    mem_a = [i for i in range(len(t_a)) if i not in held and i not in tilt]
    mem_b = [i for i in range(len(t_b)) if hashlib.sha256(t_b[i].encode()).hexdigest() not in protected]
    books_text = [t_a[i] for i in mem_a] + [t_b[i] for i in mem_b]
    words = json.loads((WORK / "vocab.json").read_text())
    n_old = len(words)
    index = {w: i for i, w in enumerate(words)}
    ids = []
    for t in books_text:
        runs, _ = scan_text(t)
        row = np.empty(len(runs), np.int32)
        for k, w in enumerate(runs):
            j = index.get(w)
            if j is None:
                j = len(words)
                index[w] = j
                words.append(w)
            row[k] = j
        ids.append(row)
    print(f"tokenised {len(ids)} books, {sum(len(r) for r in ids)/1e6:.1f}M runs, vocab {n_old} -> {len(words)} ({time.time()-t0:.0f}s)", flush=True)
    tb = time.time()
    full = RunMemory.build_chunked(ids, len(words))
    build_seconds = time.time() - tb
    pruned = full.pruned(min_count=2, orders=(4, 3))
    full_bytes = full.model_nbytes()
    del full
    pruned.save(WORK / "memory_x.npz")
    print(f"memory: {pruned.tokens/1e6:.1f}M tokens, built in {build_seconds:.0f}s, pruned {pruned.model_nbytes()/1e6:.0f} MB", flush=True)
    # side arrays: old ids unchanged, new ids appended
    letters, lengths = np.load(WORK / "letters.npy"), np.load(WORK / "lengths.npy")
    log_spell = np.load(WORK / "log_spell.npy")
    with open(WORK / "spelling.pkl", "rb") as f:
        spell = pickle.load(f)
    new = words[n_old:]
    pos = {c: k + 1 for k, c in enumerate(LETTERS)}
    lt = np.zeros((len(new), letters.shape[1]), letters.dtype)
    ln = np.zeros(len(new), lengths.dtype)
    for k, w in enumerate(new):
        codes = [pos[c] for c in w[: lt.shape[1]] if c in pos]
        lt[k, : len(codes)] = codes
        ln[k] = len(codes)
    df = np.zeros(len(words), np.int64)
    for r in ids:
        df[np.unique(r)] += 1
    idf = np.log((len(ids) + 1) / (df + 1))
    np.save(WORK / "letters_x.npy", np.concatenate([letters, lt]))
    np.save(WORK / "lengths_x.npy", np.concatenate([lengths, ln]))
    np.save(WORK / "log_spell_x.npy", np.concatenate([log_spell, [spell.logprob(w) for w in new]]))
    np.save(WORK / "idf_x.npy", idf)
    (WORK / "vocab_x.json").write_text(json.dumps(words))
    EVID.mkdir(parents=True, exist_ok=True)
    rec = dict(protocol="references/ptlm_memory_scaling_protocol.md", shard1=str(SHARD1.relative_to(ROOT)),
               shard1_sha256=SHARD1_HASH, books_shard0=len(mem_a), books_shard1=len(mem_b),
               books_total=len(ids), books_v3p=len(receipt["books"]["memory"]),
               tokens=pruned.tokens, tokens_v3p=receipt["counts"]["memory_tokens"],
               vocab_old=n_old, vocab_new=len(words), build_seconds=round(build_seconds, 1),
               model_bytes_unpruned=full_bytes, model_bytes=pruned.model_nbytes(),
               seconds_total=round(time.time() - t0, 1),
               memory_sha256=sha_file(WORK / "memory_x.npz"))
    (EVID / "data.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
