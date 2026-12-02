"""What the 322 target words that no word route can write are made of.

Codex's check (references/optical_spelling_reachability_result.md) found that the
46 accepted two-sentence answers of datasets/ilm_etym/origin_sentences hold 322
word occurrences that neither a word of the pictured page nor a word of the
writer's bank reproduces, and that no target is writable by word routes alone.
A "word" there is what stands between two spaces, so a comma or a full stop is
part of the word it follows.

This script reads those 322 occurrences from the frozen paths and sorts each by
what separates it from a word the writer could already copy.  Training pages
only; nothing is fitted.

    python3 scripts/classify_unwritable_target_words.py
"""
import collections
import gzip
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SET = ROOT / "datasets/ilm_etym/origin_sentences"
SPELL = ROOT / "references/evidence/optical_spelling"
OUT = ROOT / "references/evidence/origin_sentences_missing_words/classes.json"

EDGE = re.compile(r"^[^\w]+|[^\w]+$")          # marks at either end of a word


def core(word):
    """The word without the marks at its ends; possessive 's kept apart."""
    w = EDGE.sub("", EDGE.sub("", word))
    return re.sub(r"[’']s$", "", w)


def spelling_loss(listed, light):
    """What the fitted writer's spelling route paid for each kind (Codex's same-history comparison)."""
    use = ROOT / "references/evidence/grounded_ink_writer/spelling_use.json"
    records = json.load(open(use))["records"]["witnessed"]
    kind = {(o["case"], o["sentence"], o["word"]): o["kind"] for o in listed}
    paid = collections.defaultdict(list)
    for r in records:
        paid[kind[(r["case"].split("/")[-1], r["group"], r["word"])]].append(r)
    median = lambda v: sorted(v)[len(v) // 2]
    rows = {k: {"positions": len(v),
                "median_glyphs": median([x["glyphs"] for x in v]),
                "median_nats_spelled": round(-median([x["surface_log"] for x in v]), 2),
                "median_nats_behind_a_whole_word": round(median([x["best_whole_log"] - x["surface_log"] for x in v]), 2),
                "nats_spelled": round(-sum(x["surface_log"] for x in v), 1)}
            for k, v in paid.items()}
    total = sum(r["nats_spelled"] for r in rows.values())
    near = sum(r["nats_spelled"] for k, r in rows.items() if k in light)
    per_glyph = median([-x["conditional_log"] / x["glyphs"] for v in paid.values() for x in v])
    return {"source": "references/evidence/grounded_ink_writer/spelling_use.json (witnessed fit)",
            "sha256": hashlib.sha256(open(use, "rb").read()).hexdigest(),
            "by_kind": rows, "nats_spelled_total": round(total, 1),
            "nats_spelled_on_copy_plus_mark_or_capital": round(near, 1),
            "share": round(near / total, 3), "median_nats_per_glyph": round(per_glyph, 2)}


def main():
    reviews = json.load(open(SET / "reviews.json"))
    pages = json.load(open(SET / "pages.json"))
    cases = json.load(open(SPELL / "cases.json"))
    paths = json.load(gzip.open(SPELL / "paths.json.gz"))

    # the bank's words are stored as images; the strings known here are those
    # that some target uses through the bank ("p") route
    bank = set()
    rows = []
    for key in sorted(cases):
        r = reviews[int(key)]
        sentences = [s.split() for s in r["sentences"]]
        assert r["reviewer_accepted"]
        assert [len(s) for s in sentences] == cases[key]["target_group_word_counts"]
        for g, (sent, path) in enumerate(zip(sentences, paths[key]["word_only"])):
            for i, (w, route) in enumerate(zip(sent, path)):
                if route is not None and any(a[0] == "p" for a in route):
                    bank.add(w)
                rows.append((key, g, i, w, route is None))
    bank_cores = {core(w) for w in bank}
    bank_lower = {c.lower() for c in bank_cores}

    kinds = collections.Counter()
    by_case = collections.defaultdict(list)
    listed = []
    for key, g, i, w, missing in rows:
        if not missing:
            continue
        page = pages[int(key)]
        own = (page["source"] + " " + page["head"]).split()
        own_cores = {core(x) for x in own}
        own_lower = {c.lower() for c in own_cores}
        c = core(w)
        if c in own_cores:
            kind = "page word, marks differ"
        elif c.lower() in own_lower:
            kind = "page word, capital differs"
        elif c in bank_cores:
            kind = "bank word, marks differ"
        elif c.lower() in bank_lower:
            kind = "bank word, capital differs"
        elif any(len(c) >= 5 and len(x) >= 5 and c[:5].lower() == x[:5].lower()
                 for x in own_cores):
            kind = "another form of a page word"
        else:
            kind = "a word of neither"
        kinds[kind] += 1
        by_case[key].append(kind)
        listed.append({"case": key, "sentence": g, "word": i, "text": w, "kind": kind})

    light = {"page word, marks differ", "page word, capital differs",
             "bank word, marks differ", "bank word, capital differs"}
    total = sum(kinds.values())
    whole = sum(1 for key in cases if all(k in light for k in by_case[key]))
    left = collections.Counter(sum(1 for k in by_case[key] if k not in light) for key in cases)
    recur = collections.Counter(core(r["text"]).lower() for r in listed if r["kind"] == "a word of neither")
    result = {
        "what": "the target words of the 46 accepted answers that no word route writes, "
                "sorted by what separates each from a word the writer can copy",
        "targets": len(cases),
        "target_words": len(rows),
        "missing": total,
        "kinds": dict(kinds.most_common()),
        "copy_plus_mark_or_capital": sum(kinds[k] for k in light),
        "targets_then_writable_without_spelling": whole,
        "targets_by_words_still_to_spell": {str(k): v for k, v in sorted(left.items())},
        "words_of_neither_distinct": len(recur),
        "words_of_neither_on_two_or_more_occasions": sum(v for v in recur.values() if v >= 2),
        "bank_strings_known_here": len(bank),
        "note": "the bank's strings are known only where a target uses them, so the "
                "two bank rows are lower bounds and 'a word of neither' an upper bound",
        "inputs": {p.name: hashlib.sha256(open(p, "rb").read()).hexdigest()
                   for p in (SET / "reviews.json", SET / "pages.json",
                             SPELL / "cases.json", SPELL / "paths.json.gz")},
        "occurrences": listed,
    }
    result["spelling_loss"] = spelling_loss(listed, light)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT, "w"), ensure_ascii=False, indent=1)
    for k, v in result.items():
        if k not in ("occurrences", "inputs", "spelling_loss"):
            print(k, v)


    print({k: v for k, v in result["spelling_loss"].items() if k != "by_kind"})


if __name__ == "__main__":
    main()
