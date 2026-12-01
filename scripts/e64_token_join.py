"""E64, a second correction found after the test was registered: the join with MiniMind as registered is not a model.

Prediction 10 gave each of MiniMind's tokens "the learner's bits for its characters" and mixed the two
probabilities token by token. MiniMind's tokens are pieces of bytes. One token can be the beginning of
another, and a rare character is several tokens. The probability of a token's characters is then larger
than the probability that the next token is that token, and over all next tokens such numbers sum to more
than one. The registered join therefore credits the learner too much, and its number is an upper estimate.

A join of token probabilities needs a learner whose probabilities are of tokens. This script runs the same
learner with MiniMind's tokens as its signs (same views and settings, tokens for characters: the code by
company over the 6,400 tokens, content tokens all but the 200 most frequent, a passage ends at the line-end
token), one pass over the tokens of the training text and then of the test slice, and mixes it with MiniMind
token by token. That join is a model: both parts give every next token a probability and each sums to one.
The share is the registered 0.2, and also the best of six shares on development text for comparison.

Reads data/minimind and the frozen data/e64/mm_network.npz; writes references/evidence/e64_view_mixer/token_level_join.json.
"""

import json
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
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def learner(train, held, n, line_end):
    """Bits for every token of `held` from a learner that has read `train` once, learning as it reads on."""
    counts = np.bincount(train, minlength=n)
    S = e64.CHINESE
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(train, n)), mixer.views(**S["views"]), content=mixer.content_signs(counts), page_sign=line_end, **S["model"])
    ids = np.concatenate([train, held])
    t0 = time.process_time()
    first = m.read(ids, 0, len(train))
    got = m.read(ids, len(train), len(ids))
    return got.astype(np.float64), float(first.sum()), time.process_time() - t0


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    n = len(tok)
    line_end = tok("\n", add_special_tokens=False)["input_ids"]
    assert len(line_end) == 1
    train_text = (M / "train.txt").read_text(encoding="utf-8")
    train = np.load(M / "train_tokens.npy").astype(np.int64)
    out = dict(signs=int(n), training_tokens=int(len(train)), training_characters=len(train_text), line_end_token=int(line_end[0]))
    # development: the first 131,072 characters of dev.txt, scored by MiniMind in development
    z = np.load(M / "dev_network_bits_131072.npz")
    dev_ids, dn = z["ids"].astype(np.int64), z["bits"]
    dm, _, _ = learner(train, dev_ids, n, line_end[0])
    join = lambda s, x, y: -np.log2(s * 2.0 ** (-x) + (1 - s) * 2.0 ** (-y))
    out["development"] = dict(characters=131072, tokens=int(len(dev_ids)), learner_bits_per_character=float(dm.sum() / 131072), network_bits_per_character=float(dn.sum() / 131072),
                              joined_by_share={str(s): float(join(s, dm, dn).sum() / 131072) for s in SHARES})
    best = min(SHARES, key=lambda s: out["development"]["joined_by_share"][str(s)])
    # the test slice
    text = (M / "test_own.txt").read_text(encoding="utf-8")
    ids = np.asarray(tok(text, add_special_tokens=False)["input_ids"], np.int64)
    bn = np.load(e64.WORK / "mm_network.npz")["bits"]
    assert len(ids) == len(bn)
    bm, first, cpu = learner(train, ids, n, line_end[0])
    chars = float(len(text))
    per_block = lambda v: e64.blocks(v)
    weight = e64.blocks(np.full(len(ids), chars / len(ids)))  # characters shared evenly among tokens, for the interval's weights
    res = {}
    for name, s in (("registered_share", 0.2), ("share_chosen_on_development_text", best)):
        j = join(s, bm, bn)
        res[name] = dict(share=s, joined_bits_per_character=float(j.sum() / chars), joined_minus_network=e64.interval(per_block(j - bn), weight))
    out["test"] = dict(characters=int(chars), tokens=int(len(ids)), learner_bits_per_character=float(bm.sum() / chars), learner_bits_per_token=float(bm.mean()), network_bits_per_character=float(bn.sum() / chars),
                       better_of_the_two_at_each_token=float(np.minimum(bm, bn).sum() / chars), share_of_tokens_where_the_learner_is_better=float((bm < bn).mean()), cpu_seconds=round(cpu, 1),
                       training_text_bits_per_character=first / len(train_text), **res)
    reg = json.loads((e64.EVID / "partial_mm.json").read_text())["network"]
    out["as_registered_for_comparison"] = dict(joined_bits_per_character=reg["joined_bits_per_character"], gain=reg["network_bits_per_character"] - reg["joined_bits_per_character"],
                                               note="characters' bits given to tokens; not a model, an upper estimate")
    np.savez_compressed(e64.WORK / "mm_token_learner.npz", learner=bm, network=bn)
    (e64.EVID / "token_level_join.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
