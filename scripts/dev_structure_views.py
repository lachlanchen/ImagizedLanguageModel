"""Development (not a registered test): views of where a sentence stands.

E64's token-by-token comparison with MiniMind shows the view mixer losing most on commas, full stops,
closing brackets and quotes, and function words, and nothing at the start of a sentence. Its views see
the last five signs and the passage, but not the state of the sentence: how long the clause has run,
what bracket or quote is open, how the sentence and the clause began. Those can be counted. This script
adds such marks for every position and views over them, and measures the learner with and without them
on development text of MiniMind's file, with MiniMind's tokens as signs.

    python3 scripts/dev_structure_views.py <training tokens> [bits] [set ...]
sets: base, length, open, starts, all (default: base all)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm import mixer  # noqa: E402

M = ROOT / "data/minimind"
END, PAUSE = "。！？!?\n", "，,、；;：:"
OPEN, CLOSE = "（([【《“‘{「『", "）)]】》”’}」』"
TOGGLE = ('"', "**", "`", "'", "*", "$")
SAME = [(0, ()), (0, (1,)), (0, (1, 2))]
BASE = dict(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=SAME, stretch=SAME)


def bucket(n):
    return n if n < 6 else 6 + min(int(np.log2(n - 4) * 2), 9)


def marks(ids, strings):
    """For every position, from the signs before it: tokens since the sentence began (bucketed), since the last
    pause, what is open (the innermost opener, or a toggle with an odd count in this line), the first token
    of the sentence, the first token of the clause, the last punctuation sign."""
    kind = np.zeros(len(strings), np.int8)  # 1 sentence end, 2 pause, 3 opener, 4 closer, 5 toggle
    which = np.zeros(len(strings), np.int64)
    for i, s in enumerate(strings):
        t = s.strip() or s
        if any(c in END for c in s):
            kind[i] = 1
        elif t and all(c in PAUSE for c in t):
            kind[i] = 2
        elif t and t[-1] in OPEN:
            kind[i], which[i] = 3, OPEN.index(t[-1]) + 1
        elif t and t[0] in CLOSE:
            kind[i], which[i] = 4, CLOSE.index(t[0]) + 1
        elif t in TOGGLE:
            kind[i], which[i] = 5, 20 + TOGGLE.index(t)
    digit = np.array([s.strip().isdigit() for s in strings])
    T = len(ids)
    out = np.zeros((T, 10), np.int64)
    since_end, since_pause, first_s, first_c, last_p, since_open, sentences, last_number, second_s = 0, 0, 0, 0, 0, 0, 0, 0, 0
    stack, odd = [], set()
    for t in range(T):
        is_open = (stack[-1] if stack else 0) + 100 * (max(odd) if odd else 0)
        out[t] = (bucket(since_end), bucket(since_pause), is_open, first_s, first_c, last_p, bucket(since_open) if is_open else 0, bucket(sentences), last_number, second_s)
        s = ids[t]
        k = kind[s]
        if since_end == 0:
            first_s, second_s = s + 1, 0
            if digit[s]:
                last_number = s + 1
        elif since_end == 1:
            second_s = s + 1
        if since_pause == 0:
            first_c = s + 1
        since_end += 1
        since_pause += 1
        since_open += 1
        if k == 1:
            since_end = since_pause = 0
            sentences += 1
            last_p = s + 1
            if "\n" in strings[s]:
                stack, odd, sentences, last_number = [], set(), 0, 0
        elif k == 2:
            since_pause = 0
            last_p = s + 1
        elif k == 3:
            stack.append(int(which[s]))
            since_open = 0
            if len(stack) > 8:
                stack = stack[-8:]
        elif k == 4:
            if stack and stack[-1] == which[s]:
                stack.pop()
            last_p = s + 1
        elif k == 5:
            w = int(which[s])
            odd.symmetric_difference_update({w})
            since_open = 0
    return out


SETS = dict(
    length=[((0,), 0, ()), ((0,), 0, (1,)), ((1,), 0, ()), ((1,), 0, (1,)), ((0, 1), 0, ())],
    open=[((2,), 0, ()), ((2,), 0, (1,)), ((2, 1), 0, ())],
    starts=[((3,), 0, (1,)), ((4,), 0, (1,)), ((5,), 0, (1,)), ((3, 4), 0, ()), ((5, 1), 0, ())],
)
SETS["all"] = SETS["length"] + SETS["open"] + SETS["starts"]
SETS["opened"] = SETS["all"] + [((2, 6), 0, ()), ((2, 6), 0, (1,))]  # how long the bracket or quote has been open
SETS["lists"] = SETS["all"] + [((7,), 0, ()), ((7, 0), 0, ()), ((8, 0), 0, ()), ((8,), 0, (1,))]  # sentences so far in the passage; the last number that began a sentence
SETS["second"] = SETS["all"] + [((3, 9), 0, ()), ((3, 9), 0, (1,)), ((9,), 0, (1,))]  # the first two tokens of the sentence
SETS["classes"] = SETS["all"] + [((2, 10), 0, ()), ((2, 11), 0, ()), ((0, 10), 0, ()), ((1, 11), 0, ()), ((3, 11), 0, ()), ((2, 6, 10), 0, ())]  # structure together with the class of the last token
SETS["more"] = SETS["opened"] + SETS["lists"][len(SETS["all"]):] + SETS["second"][len(SETS["all"]):]


def main():
    from transformers import AutoTokenizer

    n_train = int(sys.argv[1])
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    names = sys.argv[3:] or ["base", "all"]
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    n = len(tok)
    strings = [tok.decode([i]) for i in range(n)]
    train = np.load(M / "train_tokens.npy").astype(np.int64)[-n_train:]
    z = np.load(M / "dev_network_bits_131072.npz")
    held, bn = z["ids"].astype(np.int64), z["bits"]
    ids = np.concatenate([train, held])
    counts = np.bincount(train, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(train, n))
    kind_of = lambda depth: np.where(tree["length"] > depth, tree["node"][:, depth], tree["nodes"] + np.arange(n))  # the class of a token: its branch at that depth of the code
    prev = np.concatenate([[0], ids[:-1]])
    aux = np.concatenate([marks(ids, strings), kind_of(5)[prev][:, None], kind_of(8)[prev][:, None]], axis=1)  # columns 10 and 11: the class of the last token, coarse and finer
    line_end = tok("\n", add_special_tokens=False)["input_ids"][0]
    res = {}
    for name in names:
        table = mixer.views(**BASE, aux=SETS.get(name, []))
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=line_end, bits=bits, high=2, match_min=4, stretch_len=4096)
        got = m.read(ids, aux=aux)[len(train):].astype(np.float64)
        del m
        res[name] = got
        print(json.dumps(dict(set=name, views=int(len(table["chain"])), bits_per_character=float(got.sum() / 131072), bits_per_token=float(got.mean()), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)
    print(json.dumps(dict(network_bits_per_character=float(bn.sum() / 131072), network_bits_per_token=float(bn.mean()))))
    if "base" in res and len(res) > 1:
        other = [k for k in res if k != "base"][-1]
        text = [strings[i] for i in held]
        for label, pick in (("commas and pauses", [any(c in PAUSE for c in s) for s in text]), ("sentence ends", [any(c in END for c in s) for s in text]),
                            ("closers", [bool(s.strip()) and s.strip()[0] in CLOSE for s in text]), ("toggles", [s.strip() in TOGGLE for s in text])):
            p = np.array(pick)
            print(f"{label:<20} {int(p.sum()):6d} tokens  base {res['base'][p].mean():.2f}  {other} {res[other][p].mean():.2f}  network {bn[p].mean():.2f} bits per token")


if __name__ == "__main__":
    main()
