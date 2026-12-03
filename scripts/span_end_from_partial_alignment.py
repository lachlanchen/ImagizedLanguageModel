"""When a copied opening should end: what the exactly reproducible pages teach, and what every page with an aligned suffix teaches.

Reads WikiSplit's training file only (train.tsv of github.com/google-research-datasets/wiki-split, CC BY-SA 4.0,
fetched into data/wikisplit, not committed), in two samples:
  "first rows"   the 65,536 rows Codex's clause-splice writer was trained on (row numbers from
                 references/evidence/clause_splice/train.locators.jsonl.gz). The file is in alphabetical order of
                 the source sentence, so these are the sources that begin with a quotation mark, a digit, "A",
                 "After", "Although" ...
  "by hash"      the rows after those whose SHA-256 has its first eight hex digits divisible by 14 (about as
                 many rows, from the whole alphabet).
No validation, tune or test row is read. Nothing here is a registered test: it is a development measurement on
training pages, made to check IlmTheory/SpanEnd.lean against data.

A page is a source sentence s and two target sentences. The writer's action writes the first as a source prefix
s[:c] and a full stop, and the second as an opening followed by the source's last words s[r:], with r >= c.
For every page whose first target is such a prefix and whose second ends with at least three source-final
words that make up at least half of it, the opening is what stands before that suffix (the longest suffix,
so the shortest opening). An opening is "copied" when it is a run of source words that ends at or before r.

  0. How many second sentences begin with a word of their source, and with two words that stand together in it.
  1. Opening lengths over all such pages, and over the pages whose opening is copied (the only pages an
     exact-reproduction rule can train on). The share copied by length; the stopping rates the two samples give.
  2. A stopping rule learned by counting, from the last word of the opening so far, the word the suffix starts
     with and the source word before the suffix: fitted on one half of the pages, once from the copied
     openings only and once from every opening, and asked on the other half's copied openings where the
     opening should end, given where it starts. Both directions of the two halves.
  3. The band page (Codex's motivating development input), as an illustration.

  python3 scripts/span_end_from_partial_alignment.py   ->  references/evidence/span_end/result.json
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "references/evidence/span_end/result.json"
TOP, ALPHA, LONGEST = 2000, 2.0, 6
BAND = ("The band was allowed to perform their scheduled concert and left for their next destination , Armenia , without hassle .".split(), 9, 10, 0, 2)


def pages(sample):
    rows = {json.loads(l)["row"] for l in gzip.open(ROOT / "references/evidence/clause_splice/train.locators.jsonl.gz", "rt")}
    last = max(rows)
    with open(ROOT / "data/wikisplit/train.tsv", "rb") as f:
        for number, raw in enumerate(f, 1):
            if sample == "first rows":
                if number > last:
                    break
                if number not in rows:
                    continue
                mark = 0
            else:
                digest = hashlib.sha256(raw).hexdigest()
                if number <= last or int(digest[:8], 16) % 14:
                    continue
                mark = int(digest[8], 16) % 2
            source, targets = raw.decode("utf-8").rstrip("\n").split("\t")
            parts = targets.split(" <::::> ")
            if len(parts) != 2:
                continue
            yield number, mark, source.split(), parts[0].split(), parts[1].split()


def analyse(s, f, g):
    """None, or dict(c, r, opening, copied_at, aligned) for a page with an exact first target and a sufficient suffix."""
    if not f or f[-1] != "." or f[:-1] != s[: len(f) - 1]:
        return None
    c, n = len(f) - 1, len(s)
    K = 0
    while K < len(g) and K < n - c and g[len(g) - 1 - K] == s[n - 1 - K]:
        K += 1
    if K < 3 or 2 * K < len(g):
        return None
    r, o = n - K, g[: len(g) - K]
    k = len(o)
    copied_at, aligned = None, 0
    for b in range(0, r):
        m = 0
        while m < k and b + m < r and s[b + m] == o[m]:
            m += 1
        aligned = max(aligned, m)
        if m == k and copied_at is None:
            copied_at = b
    if k == 0:
        copied_at = 0
    return dict(c=c, r=r, opening=o, copied_at=copied_at, aligned=aligned, resume=s[r], link=s[r - 1] if r else "<s>")


def shape(w):
    if w == "<s>":
        return w
    if not any(ch.isalnum() for ch in w):
        return "punct:" + w[:2]
    if any(ch.isdigit() for ch in w):
        return "digit"
    kind = "Cap" if w[0].isupper() and w[1:].islower() else "UP" if w.isupper() else "low" if w.islower() else "mix"
    return kind + ":" + w[-2:].lower()


class Stops:
    """Stopping rate by counting, with back-off: (last word, suffix's first word, word before the suffix), then
    their shapes, then the last word's shape, then the step."""

    def __init__(self, common):
        self.common = common
        self.stop = [Counter() for _ in range(4)]
        self.risk = [Counter() for _ in range(4)]

    def keys(self, prev, resume, link, j):
        cl = lambda w: w if w in self.common else shape(w)
        return [(min(j, LONGEST),), (shape(prev),), (shape(prev), shape(resume), shape(link)), (cl(prev), cl(resume), cl(link))]

    def learn(self, opening, resume, link):
        for j in range(len(opening) + 1):
            prev = opening[j - 1] if j else "<s>"
            for level, key in enumerate(self.keys(prev, resume, link, j)):
                self.risk[level][key] += 1
                if j == len(opening):
                    self.stop[level][key] += 1

    def rate(self, prev, resume, link, j):
        p = 0.5
        for level, key in enumerate(self.keys(prev, resume, link, j)):
            p = (self.stop[level][key] + ALPHA * p) / (self.risk[level][key] + ALPHA)
        return p

    def end(self, s, b, r):
        """The most probable length of an opening copied from s[b:], ending at or before r."""
        best, best_e, alive = -1.0, 0, 1.0
        for e in range(0, min(LONGEST, r - b) + 1):
            h = self.rate(s[b + e - 1] if e else "<s>", s[r], s[r - 1] if r else "<s>", e)
            if alive * h > best:
                best, best_e = alive * h, e
            alive *= 1.0 - h
        return best_e


def measure(sample):
    found, read, first_words, bigram, one_word = [], 0, Counter(), 0, 0
    for number, mark, s, f, g in pages(sample):
        read += 1
        first_words[s[0]] += 1
        bigram += len(g) >= 2 and any(s[i] == g[0] and s[i + 1] == g[1] for i in range(len(s) - 1))
        one_word += bool(g) and g[0] in s
        a = analyse(s, f, g)
        if a is None:
            continue
        a["row"], a["s"], a["mark"] = number, s, mark
        found.append(a)
    if sample == "first rows":  # the two halves Codex used: its bank half and its comparison half
        rows = sorted(x["row"] for x in found)
        flags = {int(json.loads(l)["id"].rsplit("/", 1)[1]): json.loads(l) for l in gzip.open(ROOT / "references/evidence/clause_opening_availability/pages.jsonl.gz", "rt")}
        for x in found:
            x["mark"] = int(x["row"] >= min(flags))
        mine = {x["row"]: x for x in found}
        check = dict(pages_flagged=len(flags),
                     strong_upper_theirs=sum(v["strong_upper"] for v in flags.values()), strong_upper_mine=sum(1 for k in flags if k in mine),
                     strong_upper_agree=sum((k in mine) == v["strong_upper"] for k, v in flags.items()),
                     strong_source_copy_theirs=sum(v["strong_source_copy"] for v in flags.values()),
                     strong_source_copy_mine=sum(1 for k in flags if k in mine and mine[k]["copied_at"] is not None),
                     strong_source_copy_agree=sum((k in mine and mine[k]["copied_at"] is not None) == v["strong_source_copy"] for k, v in flags.items()))
    else:
        check = None
    parts = [[x for x in found if x["mark"] == 0], [x for x in found if x["mark"] == 1]]

    def lengths(some):
        c = Counter(min(len(x["opening"]), LONGEST) for x in some)
        return [c[k] for k in range(LONGEST + 1)]

    def rates(count):
        out, risk = [], sum(count)
        for k in range(LONGEST):
            out.append(round(count[k] / risk, 4) if risk else None)
            risk -= count[k]
        return out

    everything, copied = lengths(found), lengths([x for x in found if x["copied_at"] is not None])
    ink = []  # a rule that learns from ink alone: at risk at step j when the opening's first j words are a source run
    for j in range(LONGEST):
        d = sum(1 for x in found if x["copied_at"] is not None and len(x["opening"]) == j)
        m = sum(1 for x in found if len(x["opening"]) > j and x["aligned"] > j)
        u = sum(1 for x in found if len(x["opening"]) > j and x["aligned"] == j)
        ink.append(dict(stops=d, went_on=m, unknown=u, rate=round(d / (d + m), 4) if d + m else None,
                        lowest=round(d / (d + m + u), 4) if d + m + u else None, highest=round((d + u) / (d + m + u), 4) if d + m + u else None))
    mean = lambda count: sum(k * v for k, v in enumerate(count)) / max(1, sum(count))
    part1 = dict(rows_read=read, first_word_of_source=dict(first_words.most_common(8)), sources_beginning_The=first_words["The"],
                 second_sentence_begins_with_a_source_word=one_word, second_sentence_begins_with_two_words_that_stand_together_in_the_source=bigram,
                 pages=len(found), copied=sum(copied), lengths_all=everything, lengths_copied=copied,
                 share_copied_by_length=[round(c / a, 4) if a else None for a, c in zip(everything, copied)],
                 mean_length_all=round(mean(everything), 3), mean_length_copied=round(mean(copied), 3), longest_bucket=f"{LONGEST} or more",
                 stopping_rate_all=rates(everything), stopping_rate_copied_only=rates(copied), stopping_rate_from_ink=ink)

    part2 = []
    for fit, ask in ((0, 1), (1, 0)):
        common = {w for w, _ in Counter(w for x in parts[fit] for w in x["opening"] + [x["resume"], x["link"]]).most_common(TOP)}
        arms, ends = {}, {}
        asked = [x for x in parts[ask] if x["copied_at"] is not None and len(x["opening"]) >= 1]
        for name, some in (("copied_only", [x for x in parts[fit] if x["copied_at"] is not None]), ("every_opening", parts[fit])):
            model = Stops(common)
            for x in some:
                model.learn(x["opening"], x["resume"], x["link"])
            by, ends[name] = {}, []
            for x in asked:
                k, e = len(x["opening"]), model.end(x["s"], x["copied_at"], x["r"])
                ends[name].append(e == k)
                b = by.setdefault(min(k, 3), dict(pages=0, right=0, short=0, long=0))
                b["pages"] += 1
                b["right"] += e == k
                b["short"] += e < k
                b["long"] += e > k
            total = {key: sum(v[key] for v in by.values()) for key in ("pages", "right", "short", "long")}
            band_s, _, band_r, band_b, band_e = BAND
            arms[name] = dict(fitted_on_openings=len(some), asked=total, by_length={("3 or more" if k == 3 else str(k)): v for k, v in sorted(by.items())},
                              band=dict(ends_after=model.end(band_s, band_b, band_r), right=band_e,
                                        stopping_rate_after=[round(model.rate(band_s[band_b + e - 1] if e else "<s>", band_s[band_r], band_s[band_r - 1], e), 4) for e in range(4)]))
        n = len(asked)
        gained = sum(b and not a for a, b in zip(ends["copied_only"], ends["every_opening"]))
        lost = sum(a and not b for a, b in zip(ends["copied_only"], ends["every_opening"]))
        part2.append(dict(fitted_on=f"half {fit}", asked_on=f"half {ask}", arms=arms, pages=n, every_opening_right_where_copied_only_wrong=gained, copied_only_right_where_every_opening_wrong=lost))
    return dict(agreement_with_codex_flags=check, lengths=part1, stopping_rule=part2)


def main():
    res = dict(what="development measurement on WikiSplit training rows; no validation, tune or test row read; not a registered test",
               settings=dict(top_words=TOP, alpha=ALPHA, longest=LONGEST, hash_rule="first eight hex digits of the row's SHA-256 divisible by 14; halves by the ninth digit"),
               samples={name: measure(name) for name in ("first rows", "by hash")})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
