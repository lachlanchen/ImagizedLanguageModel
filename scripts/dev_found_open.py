"""Development (not a registered test): what is open, found by the learner. Pairs of signs of which one closes the other, and
signs that open and close with themselves, are found by counting (`ilm.structure.find_pairs`, `find_toggles`); the mark of what
is open is added to the marks of `find_trackers`. MiniMind's tokens, development text.
    python3 scripts/dev_found_open.py <training tokens> [bits]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer, structure  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

M = ROOT / "data/minimind"


def main():
    from transformers import AutoTokenizer

    n_train = int(sys.argv[1])
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    n = len(tok)
    strings = [tok.decode([i]) for i in range(n)]
    train = np.load(M / "train_tokens.npy").astype(np.int64)[-n_train:]
    held = np.load(M / "dev_network_bits_131072.npz")["ids"].astype(np.int64)
    ids = np.concatenate([train, held])
    counts = np.bincount(train, minlength=n)
    line_end = tok("\n", add_special_tokens=False)["input_ids"][0]
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(train, n))
    t0 = time.process_time()
    sample = train[: 1 << 20]
    pairs, toggles = structure.find_pairs(sample, counts), structure.find_toggles(sample, counts, line_end)
    print(f"found in {time.process_time() - t0:.0f} CPU-seconds", flush=True)
    print("pairs:", " ".join(f"{strings[a]!r}…{strings[b]!r}({s:.2f})" for a, b, s in pairs[:24]), flush=True)
    print("toggles:", " ".join(f"{strings[s]!r}({e:.2f})" for s, e in toggles[:24]), flush=True)
    found = structure.find_trackers(sample, tree, counts)
    aux_f, views_f = structure.tracker_marks(ids, found, n)
    col = aux_f.shape[1]
    aux_o = np.concatenate([aux_f, structure.open_marks(ids, pairs, toggles, line_end, n)[:, None]], axis=1)
    views_o = views_f + [((col,), 0, ()), ((col,), 0, (1,)), ((col, 0), 0, ())]
    aux_h, views_h = structure.hand_marks(ids, strings)
    S = e64.CHINESE
    for name, aux, extra in (("found", aux_f, views_f), ("found, with what is open", aux_o, views_o), ("given", aux_h, views_h)):
        table = mixer.views(**S["views"], aux=extra)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=bits))
        got = m.read(ids, aux=aux)[len(train):].astype(np.float64)
        del m
        print(json.dumps(dict(set=name, views=int(len(table["chain"])), bits_per_character=float(got.sum() / 131072), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
