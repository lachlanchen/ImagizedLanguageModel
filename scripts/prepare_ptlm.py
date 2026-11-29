"""Prepare PTLM v1 exactly as registered in references/ptlm_v1_protocol.md.

Splits the pinned LAMBADA training shard into held (H), tilt-training (T) and
memory (M) books; tokenises them into Print-faithful runs and separators;
builds the visual-run memory and spelling route on M only; samples the
registered windows; and writes a hash receipt. Large arrays go to
data/ptlm/ (git-ignored); the receipt goes to references/evidence/ptlm_v1/.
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

from ilm.visual_lm.ptlm import P_PAGE, S_SEG  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory, SpellingRoute, Vocab, scan_text  # noqa: E402

SHARD = ROOT / "data/raw/passage-pointer/lambada-train.parquet"
SHARD_HASH = "903493579c4f687f8d01b4270eac6e3dd50593ea4c58561137b13e772311ff0c"
USED = ROOT / "references/evidence/ptlm_v1/previously_used_books.json"
WORK = ROOT / "data/ptlm"
EVID = ROOT / "references/evidence/ptlm_v1"
N_HELD, N_TILT, N_MEMORY = 64, 240, 640
PER_TILT, PER_HELD = 60, 48
WINDOW = P_PAGE + S_SEG


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def windows(n_runs, k, rng):
    slots = n_runs // WINDOW
    if slots == 0:
        return np.zeros(0, np.int64)
    phase = rng.integers(0, n_runs - slots * WINDOW + 1)
    chosen = np.sort(rng.choice(slots, size=min(k, slots), replace=False))
    return phase + chosen * WINDOW


def examples(books, ids, marks, per_book, seed):
    rng = np.random.default_rng(seed)
    page, pmark, seg, smark, book = [], [], [], [], []
    for bi in books:
        for s in windows(len(ids[bi]), per_book, rng):
            page.append(ids[bi][s : s + P_PAGE])
            pmark.append(marks[bi][s : s + P_PAGE])
            seg.append(ids[bi][s + P_PAGE : s + WINDOW])
            smark.append(marks[bi][s + P_PAGE : s + WINDOW])
            book.append(bi)
    book = np.array(book, np.int32)
    # fixed derangement for the page-blind twin: same within-book rank in the next book
    order = list(books)
    donor = np.zeros(len(book), np.int64)
    by_book = {b: np.flatnonzero(book == b) for b in order}
    for k, b in enumerate(order):
        nxt = by_book[order[(k + 1) % len(order)]]
        for r, e in enumerate(by_book[b]):
            donor[e] = nxt[r % len(nxt)]
    return dict(page=np.stack(page).astype(np.int32), page_marks=np.stack(pmark).astype(np.int8),
                seg=np.stack(seg).astype(np.int32), seg_marks=np.stack(smark).astype(np.int8),
                book=book, donor=donor)


def main():
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    if (EVID / "data.json").exists():
        raise SystemExit("Frozen PTLM data receipt already present")
    if sha_file(SHARD) != SHARD_HASH:
        raise SystemExit("Shard hash mismatch")
    used = json.loads(USED.read_text())
    used_idx = set(used["indices"])
    texts, shas = [], []
    for batch in pq.ParquetFile(SHARD).iter_batches(batch_size=32, columns=["text"]):
        for v in batch.to_pylist():
            texts.append(v["text"])
            shas.append(hashlib.sha256(v["text"].encode()).hexdigest())
    order = sorted(range(len(texts)), key=lambda i: hashlib.sha256(("ptlm-v1/" + shas[i]).encode()).digest())
    fresh = [i for i in order if i not in used_idx and shas[i] not in set(used["shas"])]
    held, tilt = fresh[:N_HELD], fresh[N_HELD : N_HELD + N_TILT]
    taken = set(held) | set(tilt)
    memory_books = [i for i in order if i not in taken][:N_MEMORY]
    assert not (set(held) & set(tilt)) and not (set(memory_books) & taken)
    print(f"split: held {len(held)} tilt {len(tilt)} memory {len(memory_books)} (fresh pool {len(fresh)})")

    vocab = Vocab()
    ids, marks = {}, {}
    for group in (memory_books, tilt, held):
        for i in group:
            runs, mk = scan_text(texts[i])
            ids[i] = vocab.encode(runs)
            marks[i] = np.array(mk, np.int8)
    print(f"tokenised {sum(len(ids[i]) for i in ids)/1e6:.1f}M runs, vocab {len(vocab)} ({time.time()-t0:.0f}s)")

    memory = RunMemory.build([ids[i] for i in memory_books], len(vocab))
    memory.save(WORK / "memory.npz")
    print(f"memory: {memory.tokens/1e6:.1f}M tokens, {memory.nbytes()/1e9:.2f} GB ({time.time()-t0:.0f}s)")

    counts = np.bincount(np.concatenate([ids[i] for i in memory_books]), minlength=len(vocab))
    spell = SpellingRoute().fit([vocab.words[k] for k in np.flatnonzero(counts)], counts[np.flatnonzero(counts)])
    log_spell = np.array([0.0, 0.0] + [spell.logprob(w) for w in vocab.words[2:]])
    log_spell[:2] = -1e9
    df = np.zeros(len(vocab), np.int64)
    for i in memory_books:
        df[np.unique(ids[i])] += 1
    idf = np.log((len(memory_books) + 1) / (df + 1))
    letters, lengths = vocab.letter_table()
    with open(WORK / "spelling.pkl", "wb") as f:
        pickle.dump(spell, f)
    np.save(WORK / "log_spell.npy", log_spell)
    np.save(WORK / "idf.npy", idf)
    np.save(WORK / "letters.npy", letters)
    np.save(WORK / "lengths.npy", lengths)
    (WORK / "vocab.json").write_text(json.dumps(vocab.words))
    print(f"spelling route and features ({time.time()-t0:.0f}s)")

    ex_t = examples(tilt, ids, marks, PER_TILT, seed=1)
    ex_h = examples(held, ids, marks, PER_HELD, seed=2)
    np.savez(WORK / "examples_T.npz", **ex_t)
    np.savez(WORK / "examples_H.npz", **ex_h)
    files = {p.name: sha_file(p) for p in sorted(WORK.iterdir()) if p.is_file()}
    receipt = dict(
        protocol_sha256=sha_file(ROOT / "references/ptlm_v1_protocol.md"),
        script_sha256=sha_file(Path(__file__)),
        shard=dict(path=str(SHARD.relative_to(ROOT)), sha256=SHARD_HASH, books=len(texts)),
        books=dict(
            held=[dict(index=i, sha=shas[i]) for i in held],
            tilt=[dict(index=i, sha=shas[i]) for i in tilt],
            memory=[dict(index=i, sha=shas[i]) for i in memory_books],
        ),
        counts=dict(
            vocab=len(vocab), memory_tokens=memory.tokens, memory_bytes=memory.nbytes(),
            tilt_examples=len(ex_t["seg"]), held_examples=len(ex_h["seg"]),
            held_targets=int(len(ex_h["seg"]) * (S_SEG - 3)), tilt_targets=int(len(ex_t["seg"]) * (S_SEG - 3)),
            runs=dict(held=int(sum(len(ids[i]) for i in held)), tilt=int(sum(len(ids[i]) for i in tilt)),
                      memory=int(sum(len(ids[i]) for i in memory_books))),
        ),
        files=files,
        seconds=round(time.time() - t0, 1),
    )
    (EVID / "data.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt["counts"], indent=1), f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
