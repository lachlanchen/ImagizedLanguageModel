"""Coverage and preference at the decisive words of Codex's two saved writers.

  python3 scripts/coverage_at_decisive_words.py

Reads references/evidence/conditional_word_witness/result.json (Codex's measurement: at the first occurrence of
each decisive word, with the correct preceding words supplied, the pooled log-probability of the page's own word
and of the exchanged word, and a lower bound on one rival). For every position it computes

  preference   p / (p + p')            the share of the own word inside the pair (what a paired score measures)
  coverage     p + p'                  the mass the pair has together
  leads        2 p + p' > 1            the condition of IlmTheory.Free.witness_leads_of_coverage: the own word is
                                       then above every third surface, whatever the rest of the mass does
  cannot lead  2 p + p' <= 1           then the rest of the mass on one surface would be at least as large
                                       (IlmTheory.Free.third_can_outrank)

and checks that no position has `leads` and Codex's `outranked` together. Writes
references/evidence/free_reply_conditions/coverage.json.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "references/evidence/conditional_word_witness/result.json"
OUT = ROOT / "references/evidence/free_reply_conditions/coverage.json"


def main():
    data = json.loads(SRC.read_text())
    out = dict(source=str(SRC.relative_to(ROOT)), writers={})
    for name, rows in data["positions"].items():
        n = len(rows)
        p = [math.exp(r["gold_log"]) for r in rows]
        q = [math.exp(r["foil_log"]) for r in rows]
        cover = [a + b for a, b in zip(p, q)]
        pref = [a / (a + b) for a, b in zip(p, q)]
        leads = [2 * a + b > 1 for a, b in zip(p, q)]
        right = [a > b for a, b in zip(p, q)]
        outranked = [bool(r["outranked"]) for r in rows]
        assert not any(l and o for l, o in zip(leads, outranked)), "a position leads by the theorem and is outranked by the measurement"
        bits = lambda xs: -sum(math.log2(max(x, 1e-300)) for x in xs) / len(xs)
        med = lambda xs: sorted(xs)[len(xs) // 2]
        sel = lambda flags: [i for i, f in enumerate(flags) if f]
        r_idx = sel(right)
        out["writers"][name] = dict(
            positions=n,
            preference_right=sum(right),
            leads_by_coverage=sum(leads),
            preference_right_and_cannot_lead_by_coverage=sum(1 for i in r_idx if not leads[i]),
            preference_right_and_outranked=sum(1 for i in r_idx if outranked[i]),
            outranked=sum(outranked),
            coverage_median=med(cover), coverage_above_half=sum(c > 0.5 for c in cover),
            binding_bits_mean=bits(pref), coverage_bits_mean=bits(cover), own_word_bits_mean=bits(p),
            binding_bits_where_right=bits([pref[i] for i in r_idx]), coverage_bits_where_right=bits([cover[i] for i in r_idx]),
            own_word_above_half=sum(a > 0.5 for a in p),
            leads_and_outranked=0,
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
