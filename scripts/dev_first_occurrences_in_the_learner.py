"""Development (not a registered test): first-occurrence counts in the shorter views of the learner's chain.

The learner's views of the last 1 to 5 signs refine one another in order, and every one of them counts every answer.
A shorter view is leaned on most where the longer context is new (IlmTheory/Parent.lean), and the rate that fits the
answers at new contexts best is the rate of first occurrences (IlmTheory/FirstMet.lean). The change tried here, and
nothing else: a view of the chain counts an answer only when the next longer view of the chain had not yet counted
that answer in its cell; the longest view counts every answer as before. No table, view or weight is added.

ilm/mixer_next.py is bound by E89 and E89b and is not changed: a copy with six more lines in the kernel is written
to data/dev/first/mixer_first.py and the development arms of scripts/dev_like_contexts.py are run with it.

    python3 -W ignore scripts/dev_first_occurrences_in_the_learner.py plain 23   the learner of counted views, first 2^23 tokens,
                                                                               against data/dev/like/base_23.npy (the same arm unchanged)
    python3 -W ignore scripts/dev_first_occurrences_in_the_learner.py field 22   E78's recipe (the learned field), first 2^22 tokens,
                                                                               against E78's frozen tok_svec_reset

Each result is added to references/evidence/price_of_views/first_occurrences_learner.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/dev/first"
OUT = ROOT / "references/evidence/price_of_views/first_occurrences_learner.json"

AT = '''                        continue
                    i = slot[v]
                    if fresh[v] == 1:
                        h = (hv[v] ^ np.uint64(j + 1)) * K3'''
PUT = '''                        continue
                    if chain[v] == 1 and v + 1 < V and chain[v + 1] == 1:  # a shorter view of the chain counts an answer only when the next longer view had not counted it in its cell
                        sn = state[v + 1]
                        if (y == 1 and sn % (L + 1) > 0) or (y == 0 and sn // (L + 1) > 0):
                            continue
                    i = slot[v]
                    if fresh[v] == 1:
                        h = (hv[v] ^ np.uint64(j + 1)) * K3'''


def kernel():
    """The copy of the library with the change, imported."""
    src = (ROOT / "ilm/mixer_next.py").read_text()
    assert src.count(AT) == 1
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / "mixer_first.py"
    new = src.replace(AT, PUT)
    if not f.exists() or f.read_text() != new:
        f.write_text(new)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(WORK))
    import mixer_first

    return mixer_first


def main(kind, lg):
    assert kind in ("plain", "field")
    name = "base" if kind == "plain" else "f_base"
    got_file = WORK / f"{name}_{lg}.npy"
    if not got_file.exists():
        m = kernel()
        import dev_like_contexts as d

        d.mixer, d.OUT = m, WORK
        d.main(name, lg)
    got = np.load(got_file).astype(np.float64)
    if kind == "plain":
        base = np.load(ROOT / f"data/dev/like/base_{lg}.npy").astype(np.float64)
        against = "the same learner with every view counting every answer (dev_like_contexts.py base)"
    else:
        base = np.asarray(np.load(ROOT / "data/e78/tok_svec_reset.npy", mmap_mode="r")[: 1 << lg], np.float64)
        against = "E78's frozen tok_svec_reset (the same recipe with every view counting every answer)"
    n = len(got)
    d_ = (got - base)[n // 2 :]
    blocks = d_.reshape(-1, 1 << 14).mean(1)
    row = dict(learner=kind, log2_tokens=lg, against=against, bits_second_half=round(float(got[n // 2 :].mean()), 4), control_second_half=round(float(base[n // 2 :].mean()), 4),
               difference_second_half=round(float(d_.mean()), 4), standard_error=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4),
               difference_by_million_tokens=[round(float(x), 4) for x in (got - base).reshape(-1, 1 << 20).mean(1)])
    print(json.dumps(row))
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if (r["learner"], r["log2_tokens"]) != (kind, lg)] + [row]
    OUT.write_text(json.dumps(dict(
        what="Development: the learner with one change, a view of the chain of the last 1 to 5 signs counts an answer only when the next longer view of the chain had not yet counted that answer in its cell "
             "(the longest counts every answer). Bits per token on the second half of the first n tokens of MiniMind's token stream, less the same learner unchanged. Nothing is added to the learner. Not a registered test.",
        rows=sorted(rows, key=lambda r: (r["learner"], r["log2_tokens"]))), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
