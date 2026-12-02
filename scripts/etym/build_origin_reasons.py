"""Join attested English etymological explanations with lexical relations and reserve disjoint families."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/ilm_etym/en"
PRIVATE = ROOT / "data/etym/private/natural_origin_reasons"
OUT = ROOT / "datasets/ilm_etym/origin_reasons"
MARK = re.compile(r"\b(because|on account of|in reference to|in allusion to)\b", re.I)
HEDGE = re.compile(
    r"\b(unclear|unknown|perhaps|possibly|probably|uncertain|disputed|tentatively|may have|might have|likely)\b",
    re.I,
)
STOP = re.compile(r"[.!?](?=\s|$)|[;\n]")


def digest(s):
    return sha256(s.encode()).hexdigest()


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def build(dest, public):
    texts = SOURCE / "etymology_text_00.jsonl.gz"
    graph = SOURCE / "words.jsonl.gz"
    counts = Counter()
    pending = {}
    for r in load(texts):
        counts["input"] += 1
        head, source = r["word"], r["text"]
        matches = list(MARK.finditer(source))
        if not (head.isalpha() and len(matches) == 1 and len(source.split()) <= 80):
            continue
        counts["one_marker_short"] += 1
        if HEDGE.search(source):
            counts["explicit_hedge"] += 1
            continue
        m = matches[0]
        start = m.end()
        while start < len(source) and source[start].isspace():
            start += 1
        finish = STOP.search(source, start)
        end = finish.start() if finish else len(source)
        while end > start and source[end - 1].isspace():
            end -= 1
        if len(source[start:end].split()) < 3:
            continue
        key = (head, r.get("etymology_number"))
        if key in pending:
            raise ValueError(f"Duplicate prose locator {key!r}")
        pending[key] = dict(
            head=head,
            sense=key[1],
            source=source,
            span=[start, end],
            marker=m.group().lower(),
            source_sha=digest(source),
        )
    entries = {}
    for r in load(graph):
        key = r["word"], r.get("etymology_number")
        if key in pending and (r.get("ancestry") or r.get("formation")):
            if key in entries:
                raise ValueError(f"Duplicate graph locator {key!r}")
            entries[key] = {
                **pending[key],
                "relation": {
                    k: r[k]
                    for k in ("formation", "formed_from", "ancestry")
                    if r.get(k)
                },
            }
    rows = list(entries.values())
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        a, b = r["span"]
        for key in (
            ("head", norm(r["head"])),
            ("text", norm(r["source"])),
            ("reason", norm(r["source"][a:b])),
        ):
            parent[root(i)] = root(seen.setdefault(key, i))
    families = defaultdict(list)
    for i, r in enumerate(rows):
        families[root(i)].append(r)
    for family in families.values():
        name = min(norm(r["head"]) for r in family)
        identity = digest("origin-why-1" + name)
        bucket = int(identity[:16], 16) % 10
        for r in family:
            r.update(
                family=identity,
                split="test"
                if bucket == 9
                else "development"
                if bucket == 8
                else "train",
            )
    rows.sort(key=lambda r: (r["head"], r["sense"] or 0))
    by_split = Counter(r["split"] for r in rows)
    meta = dict(
        inputs={p.name: sha256(p.read_bytes()).hexdigest() for p in (texts, graph)},
        counts=counts,
        records=len(rows),
        families=len(families),
        splits=by_split,
        markers=dict(Counter(r["marker"] for r in rows)),
        licence="CC BY-SA 4.0, Wiktionary contributors via Wiktextract and Kaikki",
    )
    dest.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        staged = Path(tmp) / "joined.jsonl"
        with staged.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        staged.replace(dest / "joined.jsonl")
    with (public / "locators.jsonl").open("w") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "head",
                            "sense",
                            "family",
                            "split",
                            "source_sha",
                            "span",
                            "marker",
                        )
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    meta["locators_sha"] = sha256((public / "locators.jsonl").read_bytes()).hexdigest()
    (public / "counts.json").write_text(json.dumps(meta, indent=2) + "\n")
    audit = sorted(
        (r for r in rows if r["split"] == "train"),
        key=lambda r: digest("origin-why-review|" + r["head"] + "|" + str(r["sense"])),
    )[:24]
    (dest / "review.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=PRIVATE)
    p.add_argument("--locators", type=Path, default=OUT)
    args = p.parse_args()
    build(args.output, args.locators)
