"""Prepare and seal TLA word-image translation splits from both verified sentence releases."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_translation_data as d

BASE = d.ROOT / "datasets/ilm_etym"
CORPUS = BASE / "egy/sentences.jsonl.gz"
CORPUS_SHA = "2f4eb1d5669eb6020638aa6b0a2a407725f07941692822e69d692bc4756c1e34"
PROTOCOL_SHA = "84f4e19df87e56487d4ddf77d999747a5adf7fa471a9ec67ebe3c4536979a84a"
CREDIT = {
    "earlier_egyptian": "tla_earlier_egyptian.jsonl",
    "late_egyptian": "tla_late_egyptian.jsonl",
}
ORIGINAL_RELEASE = d.ROOT / "references/evidence/tla_translation_data"
ORIGINAL_SHA = "26aaaa9412c443d13acf0ef9511a4afe02b7a1d6560059cf0786480aa7298b56"
AMENDMENT_SHA = "e28e642b47d11d5d8a799d150295947b6d78391e4126d4ce6dcb9a68e906236c"
SCHEMA = {
    "hieroglyphs",
    "transliteration",
    "lemmatization",
    "UPOS",
    "glossing",
    "translation",
    "dateNotBefore",
    "dateNotAfter",
}


def gz(path, pieces):
    with path.open("wb") as fd, gzip.GzipFile(
        filename="", fileobj=fd, mode="wb", mtime=0, compresslevel=5
    ) as stream:
        for b in pieces:
            stream.write(b)


def ledger(path, rows):
    gz(path, (d.dump(r) + b"\n" for r in rows))


def write(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def rank(tag, id):
    return d.H(d.dump([tag, id]))


def physical(w):
    return d.H(d.dump(w))


def group_keys(w):
    return {k for word in w for k in word}


def original(name):
    for p in (
        d.ROOT / "data/etym/raw" / name,
        d.ROOT / "artifacts/tla_translation_data/upstream" / name,
    ):
        if p.is_file():
            return p
    raise FileNotFoundError(name)


def joined_inputs():
    provenance = json.loads((BASE / "sources.json").read_bytes())
    rows = iter(d.records(CORPUS))
    for corpus, name in CREDIT.items():
        path = original(name)
        assert d.file_hash(path) == provenance[name]["sha256"]
        with path.open("rb") as f:
            for i, line in enumerate(f):
                upstream = json.loads(line)
                r = next(rows)
                assert set(upstream) == SCHEMA and r["id"] == f"tla:{corpus}:{i}"
                assert (
                    upstream["hieroglyphs"] == r["hieroglyphs"]
                    and upstream["translation"] == r["translation_de"]
                )
                yield r, i
    assert next(rows, None) is None


class Components:
    def __init__(self):
        self.parent = {}

    def root(self, a):
        self.parent.setdefault(a, a)
        while a != self.parent[a]:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        x, y = sorted((self.root(a), self.root(b)))
        self.parent[y] = x


def prepare():
    assert d.file_hash(CORPUS) == CORPUS_SHA and d.file_hash(d.PROTOCOL) == PROTOCOL_SHA
    assert d.file_hash(d.AMENDMENT) == AMENDMENT_SHA
    assert d.file_hash(ORIGINAL_RELEASE / "preparation.json") == ORIGINAL_SHA
    original_files = json.loads((ORIGINAL_RELEASE / "preparation.json").read_bytes())[
        "files"
    ]
    rows = []
    pool = {}
    fg = Components()
    families = defaultdict(dict)
    issues = Counter()
    formats = Counter()
    prior = Counter()
    unavailable = set()
    for i, (r, n) in enumerate(joined_inputs()):
        rid, corpus, source, target = (
            r["id"],
            r["corpus"],
            r["hieroglyphs"],
            r["translation_de"],
        )
        x, y = None, None
        for feature, present in (
            ("JSesh_markup", "<" in source or ">" in source),
            (
                "variation_selector",
                any(
                    0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF
                    for c in source
                ),
            ),
            ("layout_control", any(0x13430 <= ord(c) <= 0x1345F for c in source)),
            (
                "source_other_nonhieroglyph",
                any(not (c.isspace() or 0x13000 <= ord(c) <= 0x1342F) for c in source),
            ),
            ("target_whitespace_fold", any(c.isspace() and c != " " for c in target)),
            ("source_whitespace_fold", any(c.isspace() and c != " " for c in source)),
            ("target_nfc_changed", d.unicodedata.normalize("NFC", target) != target),
        ):
            if present:
                formats[feature] += 1
        try:
            x = d.encode(source, "source", pool)
        except ValueError as exc:
            issues["source_" + str(exc).removeprefix("source_")] += 1
        try:
            y = d.encode(target, "target", pool)
        except ValueError as exc:
            issues["target_" + str(exc)] += 1
        target_ok = y is not None and any(c.isalpha() for c in target)
        if y and not target_ok:
            issues["target_no_letter"] += 1
        hx = physical(x) if x else None
        hy = physical(y) if y else None
        if hx and not target_ok:
            unavailable.add(hx)
        for kind, key in (("block", (corpus, n // 8)), ("source", hx), ("target", hy)):
            if key is not None:
                fg.join(rid, families[kind].setdefault(key, rid))
        rows.append(
            dict(
                id=rid,
                corpus=corpus,
                row=n,
                index=i,
                source_text=source,
                target_text=target,
                source=x,
                target=y,
                hx=hx,
                hy=hy,
                target_ok=target_ok,
            )
        )
        prior["all_rows"] += 1
        prior["old_dev"] += int(i % 5 == 3)
    counts = Counter()
    eligible = []
    components = defaultdict(list)
    attachments = defaultdict(list)
    for r in rows:
        r["component"] = fg.root(r["id"])
        if r["hx"] is None:
            why = "unrenderable_source"
        elif not r["target_ok"]:
            why = "unrenderable_or_nonlinguistic_target"
        elif r["hx"] in unavailable:
            why = "unrenderable_source_mate"
        else:
            why = "eligible"
        counts[why] += 1
        if why == "eligible":
            eligible.append(r)
            components[r["component"]].append(r)
            attachments[r["hx"]].append(r)
    largest = min(components, key=lambda c: (-len(components[c]), c))
    ordered = sorted(
        set(components) - {largest},
        key=lambda c: (rank("tla-translation-component-v1", c), c),
    )
    panels = {"dev": [], "test": []}
    splits = {c: "train" for c in components}
    for i, c in enumerate(ordered[:128]):
        split = ("dev", "test")[i % 2]
        row = min(
            components[c],
            key=lambda r: (rank("tla-translation-source-v1", r["id"]), r["id"]),
        )
        panels[split].append(row)
        splits[c] = split
    training = [r for r in eligible if splits[r["component"]] == "train"]
    trainkeys = set()
    visiblekeys = set()
    readings = {}
    rosters = {}
    d.PRIVATE.mkdir(parents=True, exist_ok=True)
    d.PUBLIC.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=d.PRIVATE) as folder:
        stage = Path(folder)
        trainrows = []
        for r in training:
            trainkeys.update(group_keys(r["source"]) | group_keys(r["target"]))
            assert r["target"] == d.encode(
                r["target_text"], "target", surfaces=readings
            )
            trainrows.append(
                {
                    k: r[k]
                    for k in ("id", "component", "source", "target", "target_text")
                }
            )
        ledger(stage / "train.jsonl.gz", trainrows)
        write(
            stage / "train.readings.json",
            {k: sorted(v) for k, v in sorted(readings.items())},
        )
        for split, selected in panels.items():
            sources = []
            refs = []
            with ZipFile(stage / (split + ".sources.zip"), "w") as z:
                for r in selected:
                    raw = d.pack(r["source"], pool)
                    assert d.read(raw) == r["source"]
                    h = d.H(raw)
                    member = h + ".png"
                    z.writestr(ZipInfo(member), raw)
                    visiblekeys.update(group_keys(r["source"]))
                    src = {
                        k: r[k]
                        for k in (
                            "id",
                            "source",
                            "row",
                            "corpus",
                            "component",
                            "source_text",
                        )
                    }
                    sources.append(dict(src, png_sha256=h, member=member))
                    fields = (
                        "id",
                        "corpus",
                        "row",
                        "source_text",
                        "target_text",
                        "target",
                    )
                    entries = [{k: a[k] for k in fields} for a in attachments[r["hx"]]]
                    refs.append(dict(id=r["id"], entries=entries))
            ledger(stage / (split + ".sources.jsonl.gz"), sources)
            ledger(stage / (split + ".references.jsonl.gz"), refs)
            name = split + ".sources.jsonl.gz"
            assert d.file_hash(ORIGINAL_RELEASE / name) == original_files[name]
            assert (
                list(d.records(stage / name))
                == list(d.records(ORIGINAL_RELEASE / name))[:64]
            )
            name = split + ".sources.zip"
            assert d.file_hash(ORIGINAL_RELEASE / name) == original_files[name]
            with ZipFile(ORIGINAL_RELEASE / name) as old, ZipFile(
                stage / name
            ) as current:
                assert all(
                    old.read(s["member"]) == current.read(s["member"]) for s in sources
                )
            rosters[split] = dict(
                panel=len(selected),
                all_eligible_in_components=sum(
                    splits[r["component"]] == split for r in eligible
                ),
                old_mod5_dev=sum(r["index"] % 5 == 3 for r in selected),
                by_corpus=Counter(r["corpus"] for r in selected),
                attached_original_rows=sum(len(r["entries"]) for r in refs),
                distinct_alternatives=sum(
                    len(set(physical(e["target"]) for e in r["entries"])) for r in refs
                ),
            )
        trainkeys.add(d.H(d.WHITE))
        pool[d.H(d.WHITE)] = d.WHITE
        for name, keys in (
            ("train.ink.gz", trainkeys),
            ("sources.extra.ink.gz", visiblekeys - trainkeys),
        ):
            gz(stage / name, (pool[k] for k in sorted(keys)))
        file_pins = {p.name: d.file_hash(p) for p in sorted(stage.iterdir())}

        def metadata(split):
            rs = [r for r in rows if splits.get(r["component"]) == split]
            return {
                k: {r[k] for r in rs if r[k] is not None}
                for k in ("component", "hx", "hy")
            }

        groups = {s: metadata(s) for s in ("train", "dev", "test")}
        intersections = {
            a + "_" + b: {k: len(groups[a][k] & groups[b][k]) for k in groups[a]}
            for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))
        }
        assert all(n == 0 for v in intersections.values() for n in v.values())
        receipt = dict(
            protocol_sha256=PROTOCOL_SHA,
            amendment_sha256=AMENDMENT_SHA,
            original_preparation_sha256=ORIGINAL_SHA,
            code_sha256=d.file_hash(__file__),
            api_sha256=d.file_hash(d.__file__),
            corpus_sha256=CORPUS_SHA,
            source_manifest_sha256=d.file_hash(BASE / "sources.json"),
            originals={k: d.file_hash(original(n)) for k, n in CREDIT.items()},
            original_fields=sorted(SCHEMA),
            font_sha256={k: d.file_hash(f) for k, f in d.FONTS.items()},
            rows=len(rows),
            admission=counts,
            render_issues=issues,
            formats=formats,
            components=len(components),
            largest_train_component=largest,
            largest_eligible_rows=len(components[largest]),
            train_rows=len(training),
            train_components=len(components) - sum(map(len, panels.values())),
            train_unique_source=len({r["hx"] for r in training}),
            train_unique_target=len({r["hy"] for r in training}),
            train_prior_mod5=sum(r["index"] % 5 == 3 for r in training),
            train_source_glyphs=len(
                set().union(*(group_keys(r["source"]) for r in training))
            ),
            train_target_glyphs=len(readings),
            source_only_extra_glyphs=len(visiblekeys - trainkeys),
            prior_structural_exposure=prior,
            panels=rosters,
            cross_split_intersections=intersections,
            files=file_pins,
        )
        write(stage / "preparation.json", receipt)
        for f in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            dst = (d.PRIVATE if ".references." in f.name else d.PUBLIC) / f.name
            if dst.exists():
                assert d.file_hash(dst) == d.file_hash(f), dst.name
            else:
                f.replace(dst)
    print(d.file_hash(d.RECEIPT), counts, len(training), rosters)


if __name__ == "__main__":
    prepare()
