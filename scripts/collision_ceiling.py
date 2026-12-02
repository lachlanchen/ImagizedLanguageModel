"""The most a chooser can get right when it sees only a feature of each case.

This is `IlmTheory.Graph.successes_le_ceiling` computed on data: cases that show
the chooser the same thing get the same choice, so within each such group at
most the cases that accept the group's best single choice are answered.

Input: a JSON list, or one JSON object a line, of cases with

    "feature"     what the chooser sees (any JSON value; compared as written)
    "valid"       the choices that count as right for the case; several are
                  allowed (ties, more than one valid mention)
    "candidates"  optional: the choices on offer.  A case none of whose valid
                  choices is on offer is unavailable, and is counted apart.

    python3 scripts/collision_ceiling.py cases.jsonl
    python3 scripts/collision_ceiling.py --self-test

Use it on training cases only.  It needs no model.
"""
import collections
import json
import sys


def ceiling(cases):
    groups = collections.defaultdict(list)
    unavailable = 0
    for c in cases:
        valid = [json.dumps(v, sort_keys=True, ensure_ascii=False) for v in c["valid"]]
        if "candidates" in c:
            offered = {json.dumps(v, sort_keys=True, ensure_ascii=False) for v in c["candidates"]}
            valid = [v for v in valid if v in offered]
            if not valid:
                unavailable += 1
        groups[json.dumps(c["feature"], sort_keys=True, ensure_ascii=False)].append(set(valid))
    best = 0
    worst = []
    for feature, members in groups.items():
        votes = collections.Counter(v for m in members for v in m)
        top = votes.most_common(1)[0][1] if votes else 0
        best += top
        if top < len(members):
            worst.append((len(members) - top, len(members), feature))
    worst.sort(reverse=True)
    n = len(cases)
    return {"cases": n, "unavailable": unavailable, "groups": len(groups),
            "ceiling": best, "irreducible_errors": n - best,
            "irreducible_error_rate": round((n - best) / n, 4) if n else 0.0,
            "of_which_unavailable": unavailable,
            "largest_collisions": [{"lost": a, "cases": b, "feature": json.loads(f)} for a, b, f in worst[:10]]}


def read(path):
    text = open(path).read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def self_test():
    cases = [
        {"feature": "he", "valid": ["Ada"]},              # two cases look alike and need
        {"feature": "he", "valid": ["Ben"]},              # different referents: one is lost
        {"feature": "he", "valid": ["Ada", "Ben"]},       # either is right here: no loss
        {"feature": "she, after Ada", "valid": ["Ada"]},
        {"feature": "it", "valid": ["Cy"], "candidates": ["Ada"]},   # the referent is not on offer
    ]
    r = ceiling(cases)
    assert (r["cases"], r["ceiling"], r["irreducible_errors"], r["unavailable"]) == (5, 3, 2, 1), r
    print("self-test passed", r)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
    elif len(sys.argv) == 2:
        print(json.dumps(ceiling(read(sys.argv[1])), ensure_ascii=False, indent=1))
    else:
        sys.exit(__doc__)
