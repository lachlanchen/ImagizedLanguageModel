"""Rebuild TLA components as a graph on raw blocks and verify exact physical exposure."""

from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.etym import tla_translation_data as d

PREP_SHA = "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109"


def rank(namespace, id):
    return sha256(
        json.dumps([namespace, id], ensure_ascii=False, separators=(",", ":")).encode()
    ).digest()


def physical(w):
    chunks = b"".join(
        b"".join(bytes.fromhex(key) for key in word) + b"\xff" * 32 for word in w
    )
    return sha256(chunks).digest()


def native(seq, bank):
    # Place exact native grayscale tiles using Pillow. Check the independent layout
    # against the public decoder, including leading, internal and trailing spaces.
    n = sum(map(len, seq)) + len(seq) - 1
    page = Image.new("L", (32 * n, 32), 255)
    i = 0
    for word in seq:
        for key in word:
            cell = Image.frombytes("L", (32, 32), bank[key]).point(
                tuple(range(255, -1, -1))
            )
            page.paste(cell, (32 * i, 0))
            i += 1
        i += 1
    out = BytesIO()
    page.save(out, format="PNG")
    raw = out.getvalue()
    assert d.read(raw) == seq
    return raw


def audit():
    assert d.file_hash(d.RECEIPT) == PREP_SHA
    info = json.loads(d.RECEIPT.read_bytes())
    corpus = iter(d.records(d.ROOT / "datasets/ilm_etym/egy/sentences.jsonl.gz"))
    provenance = json.loads((d.ROOT / "datasets/ilm_etym/sources.json").read_bytes())
    addr = {}
    edges = defaultdict(set)
    exemplar = {}
    blocked = set()
    records = []
    for corpus_name in ("earlier_egyptian", "late_egyptian"):
        name = "tla_" + corpus_name + ".jsonl"
        official = next(
            p
            for p in [
                d.ROOT / "data/etym/raw" / name,
                d.ROOT / "artifacts/tla_translation_data/upstream" / name,
            ]
            if p.is_file()
        )
        assert d.file_hash(official) == provenance[name]["sha256"]
        with official.open() as f:
            for j, item in enumerate(map(json.loads, f)):
                stored = next(corpus)
                rid = f"tla:{corpus_name}:{j}"
                assert (rid, item["translation"], item["hieroglyphs"]) == (
                    stored["id"],
                    stored["translation_de"],
                    stored["hieroglyphs"],
                )
                block = corpus_name, j // 8
                keys = []
                for side, field in (
                    ("source", "hieroglyphs"),
                    ("target", "translation"),
                ):
                    try:
                        key = physical(d.encode(item[field], side))
                    except ValueError:
                        key = None
                    keys.append(key)
                    if key is not None:
                        other = exemplar.setdefault((side, key), block)
                        edges[block].add(other)
                        edges[other].add(block)
                x, y = keys
                ok = y is not None and any(ch.isalpha() for ch in item["translation"])
                if x and not ok:
                    blocked.add(x)
                addr[rid] = len(records)
                records.append((rid, block, x, y, ok, item))
    assert next(corpus, None) is None and len(records) == info["rows"]
    names = {}
    grouped = defaultdict(list)
    for rid, block, *_ in records:
        grouped[block].append(rid)
    for start in grouped:
        if start in names:
            continue
        reached = {start}
        todo = [start]
        while todo:
            for other in edges[todo.pop()]:
                if other not in reached:
                    reached.add(other)
                    todo.append(other)
        name = min(rid for block in reached for rid in grouped[block])
        names.update({block: name for block in reached})
    eligible = defaultdict(list)
    alternatives = defaultdict(list)
    for rid, block, x, y, okay, _ in records:
        if x is not None and okay and x not in blocked:
            eligible[names[block]].append(rid)
            alternatives[x].append(rid)
    largest = min(eligible, key=lambda c: (-len(eligible[c]), c))
    others = sorted(
        set(eligible) - {largest},
        key=lambda c: (rank("tla-translation-component-v1", c), c),
    )
    assignment = {c: "train" for c in eligible}
    for i, c in enumerate(others[:128]):
        assignment[c] = ("dev", "test")[i % 2]
    train = d.train_palette()
    assert all(d.H(v) == k for k, v in train.items())
    expected = {
        r for c, rows in eligible.items() if assignment[c] == "train" for r in rows
    }
    previous = -1
    n = 0
    for row in d.train():
        i = addr[row.id]
        assert previous < i
        previous = i
        expected.remove(row.id)
        rid, block, x, y, _, item = records[i]
        assert names[block] == row.component and item["translation"] == row.target_text
        assert (physical(row.source), physical(row.target)) == (x, y)
        n += 1
    assert not expected and n == info["train_rows"]
    report = {}
    public = d.palette()
    audiences = defaultdict(lambda: defaultdict(set))
    for rid, block, x, y, _, item in records:
        audience = assignment.get(names[block])
        if audience:
            audiences[audience]["component"].add(names[block])
            for k, v in (("source", x), ("target", y)):
                if v:
                    audiences[audience][k].add(v)
    cross = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        cross[a + "_" + b] = {
            k: len(v & audiences[b][k]) for k, v in audiences[a].items()
        }
        assert not any(cross[a + "_" + b].values())
    for k, s in enumerate(("dev", "test")):
        projection = list(d.inputs(s))
        first = [
            min(
                eligible[c],
                key=lambda rid: (rank("tla-translation-source-v1", rid), rid),
            )
            for c in others[k:128:2]
        ]
        assert first == [p.id for p in projection]
        rawrefs = []
        old_mod5 = 0
        count = 0
        with ZipFile(d.PUBLIC / (s + ".sources.zip")) as archive:
            for r in projection:
                i = addr[r.id]
                rid, block, x, y, _, item = records[i]
                assert (
                    r.component == names[block] and r.source_text == item["hieroglyphs"]
                )
                assert (
                    native(r.source, public)
                    == r.png
                    == archive.read(d.H(r.png) + ".png")
                )
                old_mod5 += i % 5 == 3
                entries = []
                for other in alternatives[x]:
                    record = records[addr[other]][-1]
                    _, series, num = other.split(":")
                    entries.append(
                        dict(
                            id=other,
                            corpus=series,
                            row=int(num),
                            source_text=record["hieroglyphs"],
                            target_text=record["translation"],
                            target=d.render_known(record["translation"]),
                        )
                    )
                rawrefs.append(d.dump(dict(id=rid, entries=entries)) + b"\n")
                count += len(entries)
        # Match the sealed reference hash directly from the publishers' files.
        # This audit does not use the private held ledger or any model prediction.
        out = BytesIO()
        with gzip.GzipFile(
            filename="", fileobj=out, mtime=0, compresslevel=5, mode="wb"
        ) as g:
            g.writelines(rawrefs)
        assert d.H(out.getvalue()) == info["files"][s + ".references.jsonl.gz"]
        report[s] = dict(
            sources=len(first),
            replayed_pngs=len(projection),
            prior_structural_dev=old_mod5,
            attached_original_rows=count,
            reconstructed_ref_sha256=d.H(out.getvalue()),
        )
    return dict(
        preparation_sha256=PREP_SHA,
        script_sha256=d.file_hash(__file__),
        original_rows=len(records),
        raw_blocks=len(grouped),
        eligible_components=len(eligible),
        fit_components=sum(s == "train" for s in assignment.values()),
        fit_rows_checked=n,
        fit_palette_tiles=len(train),
        all_physical_intersections=cross,
        panels=report,
    )


if __name__ == "__main__":
    p = d.PUBLIC / "independent_recount.json"
    out = (json.dumps(audit(), indent=2) + "\n").encode()
    assert not p.exists() or p.read_bytes() == out
    p.write_bytes(out)
    print(d.H(out))
