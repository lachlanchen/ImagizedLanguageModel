"""Does a model of natural English, which never saw the rule, tell a rule-made target with an error from a sound one?

  python3 scripts/judge_rule_made_targets.py

Reads Codex's review of 68 replies of its span writer on DiscoFuse sources
(references/evidence/visual_span_grammar/english_review: the natural source sentence, the two-sentence reply, and
one reader's verdicts `grammar` and `meaning`). Each reply and each source is scored alone, character by
character, by the committed English count model (models/reader_en, built from WikiText-2; it has not seen
DiscoFuse or its rules). Three statistics of a reply against its own source:

  mean     bits a character of the reply minus bits a character of the source
  window   the costliest stretch of 12 characters in the reply minus the costliest in the source
  worst    the costliest single character in the reply minus the costliest in the source

For each, the chance that a reply judged ungrammatical gets a higher value than a reply judged grammatical
(the area under the curve; one half is no information), and the same for the verdict on meaning.
This is the observable test of the assumption in IlmTheory.Free.teacher_error_from_disagreement: a judge whose
errors do not follow the teacher's. Writes references/evidence/free_reply_conditions/natural_judge.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
REVIEW = ROOT / "references/evidence/visual_span_grammar/english_review"
OUT = ROOT / "references/evidence/free_reply_conditions/natural_judge.json"


LEAD = ("The river rises in the hills to the north of the town and flows south for about forty miles before it "
        "reaches the sea . For most of its length it is shallow , and in a dry summer it can be crossed on foot . ")


def char_bits(reader, text):
    """Bits of each character of `text`, read after a fixed neutral passage (the count model reads in windows of
    CTX characters, so a short text is placed after a lead of whole windows and the stream is filled out with
    spaces; only the characters of `text` are returned)."""
    from ilm import reader as lib

    e14 = lib.e14
    ctx = e14.CTX
    lead = (LEAD * (1 + 2 * ctx // len(LEAD)))[: 2 * ctx]
    body = lead + text
    body += " " * (ctx - (len(body) - 1) % ctx)
    ids = reader.encode(body)
    feat = reader._features(ids)
    bits = e14.apply(feat, reader.par, len(reader.vocab)) if reader.copy is None else reader._bits(feat, *reader._copy_features(ids))
    bits = np.asarray(bits, np.float64).reshape(-1)
    return bits[len(lead) - 1 : len(lead) - 1 + len(text)]  # bits[k] is the cost of character k + 1


def stats(b):
    w = np.convolve(b, np.ones(12), mode="valid") if len(b) >= 12 else np.array([b.sum()])
    return dict(mean=float(b.mean()), window=float(w.max()), worst=float(b.max()))


def auc(pos, neg):
    """Chance that a value from `pos` is above a value from `neg` (ties count one half)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main():
    from ilm.reader import Reader

    reader = Reader.load(ROOT / "models/reader_en")
    panel = json.loads((REVIEW / "panel.json").read_text())
    verdict = {v["id"]: v for v in json.loads((REVIEW / "verdicts.json").read_text())}
    rows = []
    for item in panel:
        reply = " ".join(item["answer"])
        s, r = stats(char_bits(reader, item["source"])), stats(char_bits(reader, reply))
        v = verdict[item["id"]]
        rows.append(dict(id=item["id"], grammar=bool(v["grammar"]), meaning=bool(v["meaning"]), source=s, reply=r,
                         difference={k: r[k] - s[k] for k in s}))
    out = dict(panel=str(REVIEW.relative_to(ROOT)), judge="models/reader_en", replies=len(rows),
               ungrammatical=sum(not r["grammar"] for r in rows), meaning_lost=sum(not r["meaning"] for r in rows), area_under_curve={})
    for what in ("grammar", "meaning"):
        bad = [r for r in rows if not r[what]]
        good = [r for r in rows if r[what]]
        out["area_under_curve"][what] = {k: auc([r["difference"][k] for r in bad], [r["difference"][k] for r in good]) for k in ("mean", "window", "worst")}
        out["area_under_curve"][what + "_reply_alone"] = {k: auc([r["reply"][k] for r in bad], [r["reply"][k] for r in good]) for k in ("mean", "window", "worst")}
    # the spread a random labelling of the same sizes would give, for scale
    rng = np.random.default_rng(0)
    vals = np.array([r["difference"]["window"] for r in rows])
    n_bad = out["ungrammatical"]
    null = []
    for _ in range(2000):
        p = rng.permutation(len(vals))
        null.append(auc(vals[p[:n_bad]], vals[p[n_bad:]]))
    out["random_labelling_95_percent"] = [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))]
    out["rows"] = rows
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
