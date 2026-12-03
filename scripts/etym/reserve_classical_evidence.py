"""Reserve source-only classical headword families without reading any commentary target."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from unicodedata import normalize

from scripts.etym import prepare_duan_commentary as data
from ilm.visual_lm.duan_page import tile_key

ROOT = data.ROOT
OUT = ROOT / "references/evidence/classical_evidence_assessment"
REG = ROOT / "references/classical_evidence_assessment_protocol.md"
SALT = "classical-evidence-family-v1|"
ELIGIBLE = {"fewer_than_two_visible_clauses", "fewer_than_two_answered_clauses"}
JSON_STRING = rb'"(?:[^"\\]|\\.)*"'
TEXT = re.compile(rb'(?<!\\)"text"\s*:\s*(' + JSON_STRING + rb'|null)\s*,\s*"note"\s*:')
HEAD = re.compile(rb'"lang"\s*:\s*"zh"\s*,\s*"head"\s*:\s*(' + JSON_STRING + rb")")
MARK = re.compile(rb',\s*"lm"\s*:')
RETAINED = re.compile(rb',\s*"clauses"\s*:')
NOTES = re.compile(rb',\s*"notes"\s*:')


class Families:
    def __init__(self):
        self.parent = {}

    def find(self, h):
        h = normalize("NFKC", h)
        root = self.parent.setdefault(h, h)
        while root != self.parent[root]:
            root = self.parent[root]
        while h != root:
            h, self.parent[h] = self.parent[h], root
        return root

    def link(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def prefix(line, mark):
    match = mark.search(line)
    if not match:
        raise ValueError("Missing source boundary")
    return json.loads(line[: match.start()] + b"}")


def reserve():
    zh = ROOT / "datasets/ilm_etym/zh"
    library = ROOT / "data/chinese_origin_library_v1/origin.sqlite3"
    atlas = ROOT / "artifacts/glyph_atlas_v1/sources.json"
    stream = ROOT / "artifacts/dictionary_stream_v1/corpus.json"
    graph = ROOT / "artifacts/word_graph_v1/corpus.json"
    parts = ROOT / "datasets/ilm_etym/pictured_parts/zh.jsonl.gz"
    variants = zh / "unihan.jsonl.gz"
    shuowen = zh / "shuowen.jsonl.gz"
    files = [
        REG,
        Path(__file__),
        data.SOURCE,
        data.FONT,
        data.RECEIPT,
        library,
        atlas,
        stream,
        graph,
        parts,
        variants,
        shuowen,
    ]
    if (
        data.hashfile(data.SOURCE) != data.SOURCE_HASH
        or data.hashfile(data.FONT) != data.FONT_HASH
    ):
        raise ValueError("Raw edition or font differs")
    fam = Families()
    for row in data.read_rows(variants):
        for vs in row.get("variants", {}).values():
            for other in vs:
                fam.link(row["char"], other)
    for row in data.read_rows(shuowen):
        for v in row.get("variants", []):
            if v.get("char"):
                fam.link(row["char"], v["char"])
    old = {}
    for split in ("train", "dev", "test", "demo"):
        path = data._bound(split + ".sources.jsonl.gz")
        files.append(path)
        with gzip.open(path, "rb") as f:
            old[split] = {prefix(line, RETAINED)["char"] for line in f}
    old["pictured_parts"] = {r["word"] for r in data.read_rows(parts)}
    qa = MARK.split(stream.read_bytes(), maxsplit=1)
    if len(qa) != 2:
        raise ValueError("Missing boundary before private dictionary prose")
    old["dictionary_stream"] = {json.loads(h) for h in HEAD.findall(qa[0])}
    if not old["dictionary_stream"]:
        raise ValueError("No Chinese heads in dictionary-stream roster")
    old["historical_atlas"] = {r["char"] for r in json.loads(atlas.read_bytes())}
    with sqlite3.connect(
        library.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        old["hanziyuan_queries"] = {
            h for (h,) in db.execute("SELECT headword FROM query")
        }
    old["word_graph"] = {r["head"] for r in json.loads(graph.read_bytes())["triples"]}
    excluded = data._bound("excluded_entries.jsonl.gz")
    files.append(excluded)
    allowed = {
        r["raw_row"]: r for r in data.read_rows(excluded) if r["reason"] in ELIGIBLE
    }
    byfamily = defaultdict(list)
    with gzip.open(data.SOURCE, "rb") as f:
        for i, line in enumerate(f):
            if i in allowed:
                hdr = prefix(line, NOTES)
                eid = "duan/" + str(hdr["id"])
                if eid != allowed[i]["id"]:
                    raise ValueError("Changed raw ordinal")
                h = hdr["char"]
                byfamily[fam.find(h)].append((i, h))
    initial = set(byfamily)
    remaining = initial.copy()
    counters = {}
    for name, heads in old.items():
        overlap = initial & {fam.find(h) for h in heads}
        removed = overlap & remaining
        remaining -= removed
        counters[name] = dict(
            heads=len(heads),
            candidate_families_overlapping=len(overlap),
            additional_removed=len(removed),
            remaining=len(remaining),
        )
    indices = {i: family for family in remaining for i, _ in byfamily[family]}
    options = defaultdict(list)
    with gzip.open(data.SOURCE, "rb") as f:
        for i, line in enumerate(f):
            if i not in indices:
                continue
            h = prefix(line, NOTES)["char"]
            for ordinal, value in enumerate(TEXT.findall(line)):
                lemma = data.normalize(json.loads(value))
                if 0 < len(lemma) <= 96:
                    options[indices[i]].append(
                        dict(
                            raw_row=i,
                            entry_id=allowed[i]["id"],
                            headword=h,
                            ordinal=ordinal,
                            lemma=lemma,
                        )
                    )
    alphabet = {
        c for rows in options.values() for r in rows for c in r["lemma"] + r["headword"]
    }
    codes, ink, *_ = data.make_palette([{"pairs": [("".join(sorted(alphabet)), "")]}])
    keys = {ch: tile_key(ink[j]) for ch, j in codes.items()}
    picked = []
    possible = 0
    for family in sorted(remaining, key=lambda h: sha256((SALT + h).encode()).digest()):
        choice = next(
            (
                r
                for r in options[family]
                if all(c in keys for c in r["headword"] + r["lemma"])
            ),
            None,
        )
        if choice is None:
            continue
        possible += 1
        if len(picked) < 128:
            picked.append(
                choice
                | dict(
                    id=choice["entry_id"] + "/source/" + str(choice["ordinal"]),
                    family=family,
                    source_keys=[keys[c] for c in choice["lemma"]],
                    head_keys=[keys[c] for c in choice["headword"]],
                    original_split=allowed[choice["raw_row"]]["split"],
                    prior_exclusion=allowed[choice["raw_row"]]["reason"],
                )
            )
    with TemporaryDirectory(dir=OUT.parent) as t:
        stage = Path(t) / "release"
        stage.mkdir()
        data.write_gzip(stage / "sources.jsonl.gz", map(data.line, picked))
        usable = {k for r in picked for k in r["head_keys"] + r["source_keys"]}
        bank = sorted((k, ink[codes[c]]) for c, k in keys.items() if k in usable)
        data.write_gzip(stage / "source_tiles.bin.gz", dict(bank).values())
        report = dict(
            raw_structural_exclusions=len(allowed),
            initial_distinct_headwords=len(
                {h for rs in byfamily.values() for _, h in rs}
            ),
            initial_variant_families=len(initial),
            exclusions=counters,
            source_renderable_families=possible,
            reserved=len(picked),
            panel_ids=[r["id"] for r in picked[:24]],
            old_split_counts=dict(Counter(r["original_split"] for r in picked)),
            dispositions=dict(Counter(r["prior_exclusion"] for r in picked)),
            inputs={
                str(p.relative_to(ROOT))
                if p.is_relative_to(ROOT)
                else str(p): data.hashfile(p)
                for p in files
            },
            files={p.name: data.hashfile(p) for p in stage.iterdir()},
        )
        (stage / "reservation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
        if OUT.exists():
            if any(
                not (OUT / p.name).exists()
                or (OUT / p.name).read_bytes() != p.read_bytes()
                for p in stage.iterdir()
            ):
                raise ValueError("Reservation differs from existing receipt")
        else:
            stage.rename(OUT)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("files", "inputs", "panel_ids")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    reserve()
