"""Development: a counting reader of requests with unlimited reach (ordered pairs of words).

The fragment memory matches runs of one to four cells and so cannot tell "the X, not the Y" from "the Y, not the X"
when the deciding word is far from the names (references/evidence/scope_ladder_v1). The smallest counted reader that
can: besides each word of the question, every ordered pair of words (a before b, at any distance) is a feature, and
the intent is the one under which the question's features are most probable by counts over the training questions
(naive Bayes, add-one-half smoothing, each kind of feature normalised by the number of such features in the question).
Words are runs of Latin letters, lower-cased; each Chinese character is a word. Nothing is tuned.

Trained on Codex's expanded bank of 2,080 questions for four intents (scripts/evidenced_origin_data.py); scored on
material already scored by others or written for development: the panels of the evidenced-origin comparison, the 24
reserved questions of the optical-question comparison, and the scope ladder. The held and matched test requests of
word_graph_requests_v1 are not read.

    python3 scripts/dev_ordered_pair_reader.py
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.predict_origin_request_intents import INTENTS, banks  # noqa: E402

OUT = ROOT / "references/evidence/scope_ladder_v1/ordered_pair_reader.json"


def words(text):
    return [w.lower() for w in re.findall(r"[A-Za-z']+|[㐀-鿿]", text)]


def features(text, pairs):
    w = words(text)
    f = [("w", a) for a in w]
    if pairs:
        f += [("p", w[i], w[j]) for i in range(len(w)) for j in range(i + 1, len(w))]
    return f


class Reader:
    def __init__(self, bank, pairs):
        self.pairs = pairs
        self.counts = [Counter() for _ in bank]
        self.total = [Counter() for _ in bank]
        vocab = set()
        for i, group in enumerate(bank):
            for q in group:
                for f in features(q, pairs):
                    self.counts[i][f] += 1
                    self.total[i][f[0]] += 1
                    vocab.add(f)
        self.size = Counter(f[0] for f in vocab)
        self.prior = [math.log(len(g) / sum(len(x) for x in bank)) for g in bank]

    def scores(self, text):
        fs = features(text, self.pairs)
        n = Counter(f[0] for f in fs)
        out = []
        for i in range(len(self.counts)):
            s = self.prior[i]
            for f in fs:  # each kind of feature weighs as one question's worth, however many pairs a long question has
                s += math.log((self.counts[i][f] + 0.5) / (self.total[i][f[0]] + 0.5 * self.size[f[0]])) / n[f[0]]
            out.append(s)
        return out

    def intent(self, text):
        s = self.scores(text)
        return INTENTS[s.index(max(s))]


def main():
    narrow, expanded = banks()
    res = dict(what="naive Bayes over words and ordered pairs of words, trained on the expanded bank of 2,080 questions; development", readers={})
    evid = ROOT / "references/evidence"
    reserved = json.loads((evid / "optical_question_v1/questions.json").read_text())
    ladder = json.loads((evid / "scope_ladder_v1/pairs.json").read_text())["pairs"]
    for name, pairs in (("words_only", False), ("words_and_ordered_pairs", True)):
        r = Reader(expanded, pairs)
        out = {}
        for panel in ("panel", "qualified", "paraphrases"):
            prompts = json.loads((evid / f"evidenced_origin_v1/{panel}.json").read_text())["prompts"]
            out[f"origin_{panel}_slots_of_32"] = sum(r.intent(t) == key.split("/")[1] for key, texts in prompts.items() for t in texts)
        out["optical_reserved_of_24"] = sum(r.intent(q) == intent for lang in reserved.values() for intent, qs in lang.items() for q in qs)
        rung = {}
        for p in ladder:
            got = [r.intent(m["text"]) for m in p["members"]]
            right = [g == m["wanted"] for g, m in zip(got, p["members"])]
            o = rung.setdefault(f"{p['language']}/{p['rung']}", dict(blind_up_to=p["blind_up_to"], pairs=0, both_right=0, members_right=0, changed=0))
            o["pairs"] += 1
            o["both_right"] += all(right)
            o["members_right"] += sum(right)
            o["changed"] += got[0] != got[1]
        out["scope_ladder"] = rung
        out["scope_ladder_pairs_both_right_of_30"] = sum(o["both_right"] for o in rung.values())
        res["readers"][name] = out
        print(name, {k: v for k, v in out.items() if k != "scope_ladder"}, {k: (v["both_right"], v["changed"]) for k, v in rung.items()})
    res["for_comparison"] = dict(fragment_memory=dict(origin_panel_slots_of_32=25, origin_qualified_slots_of_32=29, origin_paraphrases_slots_of_32=26, optical_reserved_of_24=16, scope_ladder_pairs_both_right_of_30=0),
                                 codex_local_convolutions=dict(optical_reserved_of_24=11, scope_ladder_pairs_both_right_of_30=1), codex_persistent_field=dict(scope_ladder_pairs_both_right_of_30=4))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
