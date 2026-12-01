"""Where MiniMind is ahead of the view mixer, on the held-back slice of MiniMind's text (after E64).

Both learners give every token of the slice a number of bits: MiniMind as released, and the view mixer
that reads MiniMind's tokens (scripts/e64_token_join.py; one pass over the tokens of 8.4 million
characters, then the slice). Because both are probabilities of the same tokens, they can be compared
token by token. The tokens are sorted into kinds and the gap is split among the kinds:
how far into its passage a token stands (a passage ends at a line end); whether the same token already
stands earlier in the passage; how many bits the mixer needed for it.

Reads data/e64/mm_token_learner.npz and mm_network.npz; writes
references/evidence/e64_view_mixer/where_the_network_is_ahead.json. No model is run.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e64_view_mixer as e64  # noqa: E402


def main():
    text = (ROOT / "data/minimind/test_own.txt").read_text(encoding="utf-8")
    z = np.load(e64.WORK / "mm_token_learner.npz")
    bm, bn = z["learner"], z["network"]
    off = np.load(e64.WORK / "mm_network.npz")["off"]
    from transformers import AutoTokenizer

    ids = np.asarray(AutoTokenizer.from_pretrained(ROOT / "data/minimind/MiniMind2-Small")(text, add_special_tokens=False)["input_ids"])
    assert len(ids) == len(bm) == len(off)
    total = float(len(text))
    line_start = np.zeros(len(text) + 1, np.int64)
    last = 0
    for i, c in enumerate(text):
        line_start[i] = last
        if c == "\n":
            last = i + 1
    line_start[len(text)] = last
    first = off[:, 0]
    into = first - line_start[first]
    passage = np.searchsorted(np.unique(line_start), line_start[first])
    seen, earlier = set(), np.zeros(len(ids), bool)
    for k in range(len(ids)):  # does this token already stand earlier in the same passage?
        key = (int(passage[k]), int(ids[k]))
        earlier[k] = key in seen
        seen.add(key)

    def split(name, keys, labels):
        rows = []
        for lab in labels:
            m = keys == lab
            if m.sum():
                rows.append(dict(kind=lab, share_of_tokens=float(m.mean()), mixer_bits_per_token=float(bm[m].mean()), network_bits_per_token=float(bn[m].mean()),
                                 gap_in_bits_per_character_of_the_whole_slice=float((bm[m].sum() - bn[m].sum()) / total)))
        return dict(by=name, rows=rows)

    bucket = lambda v, edges, names: np.array(names)[np.searchsorted(edges, v, side="right")]
    place = ["0 to 15", "16 to 63", "64 to 255", "256 and more"]
    sure = ["under 1", "1 to 4", "4 to 8", "8 to 12", "12 and more"]
    tables = [split("characters into the passage", bucket(into, [16, 64, 256], place), place),
              split("whether the token stands earlier in the passage", np.where(earlier, "stands earlier", "new to the passage"), ["stands earlier", "new to the passage"]),
              split("how many bits the mixer needed for the token", bucket(bm, [1, 4, 8, 12], sure), sure)]
    res = dict(text="data/minimind/test_own.txt", characters=int(total), tokens=int(len(ids)), mixer_bits_per_character=float(bm.sum() / total), network_bits_per_character=float(bn.sum() / total),
               share_of_tokens_where_the_mixer_is_better=float((bm < bn).mean()), tables=tables,
               note="the mixer here reads MiniMind's tokens; MiniMind was trained on the whole file, this slice included, and on about fifty times more of it; each of MiniMind's windows of 512 tokens starts afresh")
    (e64.EVID / "where_the_network_is_ahead.json").write_text(json.dumps(res, indent=1) + "\n")
    for t in tables:
        print("\n" + t["by"])
        for r in t["rows"]:
            print(f"  {r['kind']:<20} {100 * r['share_of_tokens']:5.1f}% of tokens  mixer {r['mixer_bits_per_token']:6.3f}  network {r['network_bits_per_token']:6.3f} bits per token  gap {r['gap_in_bits_per_character_of_the_whole_slice']:+.3f}")
    print(json.dumps({k: v for k, v in res.items() if k != "tables"}, indent=1))


if __name__ == "__main__":
    main()
