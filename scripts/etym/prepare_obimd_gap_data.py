"""Enroll authentic OBIMD groups by piece, then release visible strips and separate edition labels."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile, ZipInfo

import pyarrow.parquet as pq

from scripts.etym import obimd_gap_data as d

BASE = d.ROOT / "datasets/ilm_etym"
CORPUS = BASE / "zh/oracle_corpus.jsonl.gz"
GLYPHS = BASE / "glyphs/obimd_oracle.parquet"
PINS = {
    CORPUS: "082404fb3c51efb72dae82c23563cc84bf1d5238d19964a42e9bccdfad8e1cc8",
    GLYPHS: "5b292d056a005e1f99a9b908acb904e1fee7d0e59423d896fc1dc116b6ec2995",
}
KIND = re.compile(r"InscriptionSentence[0-9]*")
ABSENT = {"", "?", "？", "□", "〓", "�", "未識", "未知", "unknown", "null", "n/a"}


def rank(*values):
    return d.digest(d.compact(values))


def label(raw):
    return (
        raw if isinstance(raw, str) and raw.strip().casefold() not in ABSENT else None
    )


def reading_type(v):
    if not v:
        return "missing"
    if unicodedata.category(v) == "Co":
        return "private_use"
    if unicodedata.name(v, "").startswith(
        ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
    ):
        return "han"
    return "other"


class Components:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, x, y):
        a, b = sorted((self.root(x), self.root(y)))
        self.parent[b] = a


def images():
    ix = defaultdict(list)
    pool = {}
    duplicates = Counter()
    cols = (
        "glyph_id",
        "piece",
        "group",
        "order",
        "group_kind",
        "label",
        "char",
        "bits",
        "source",
        "stage",
    )
    row = 0
    for batch in pq.ParquetFile(GLYPHS).iter_batches(
        batch_size=4096, columns=cols, use_threads=False
    ):
        arrays = batch.to_pydict()
        for gid, piece, group, order, kind, annot, cp, b, source, stage in zip(
            *(arrays[k] for k in cols), strict=True
        ):
            d.require(
                source == "OBIMD facsimile"
                and stage == "oracle"
                and gid == f"obimd:{piece}:{group}:{order}"
                and len(b) == 512,
                "Malformed native Parquet address",
            )
            h = d.digest(b)
            if b != d.ZERO:
                pool.setdefault(h, b)
            ix[gid].append((piece, kind, annot, cp, h if b != d.ZERO else None, row))
            duplicates[gid] += 1
            row += 1
    return (
        ix,
        pool,
        dict(
            parquet_rows=row,
            distinct_glyph_ids=len(ix),
            duplicate_glyph_ids=sum(v > 1 for v in duplicates.values()),
        ),
    )


def joins(s, piece, kind, ix):
    gid = s["glyph_id"]
    if gid is None:
        return None, None, "no_glyph_id"
    exact = [
        (h, idx)
        for p, k, sign_id, c, h, idx in ix.get(gid, ())
        if (p, k, sign_id, c) == (piece, kind, s["label"], s["char"])
    ]
    if not exact:
        return None, None, "unmatched_address"
    if len({h for h, i in exact}) > 1:
        return None, None, "ambiguous_address"
    h, i = exact[0]
    if h is None:
        return None, None, "empty_ink"
    return h, i, "repeated_identical" if len(exact) > 1 else "joined"


def starts(labels, cells):
    return [
        k
        for k in range(1, len(labels) - 2)
        if labels[k] is not None
        and labels[k + 1] is not None
        and all(cells[k - 1 : k + 3])
    ]


def mask_address(piece, line, group, eligible):
    return min(
        eligible, key=lambda k: (rank("obimd-gap-mask-v1", piece, line, group, k), k)
    )


def substantial(seq):
    ids = [s for s in seq if s is not None]
    return len(ids) >= 4 and len(set(ids)) >= 2


def split_of(component):
    v = int(rank("obimd-gap-split-v1", component)[:16], 16) % 100
    return "train" if v < 80 else "dev" if v < 90 else "test"


def records(ix):
    kept = []
    census = Counter()
    statuses = Counter()
    for line, p in enumerate(d.rows(CORPUS)):
        census["piece_rows"] += 1
        piece = p["piece"]
        for gi, g in enumerate(p["groups"]):
            census["groups"] += 1
            if not isinstance(g["kind"], str) or not KIND.fullmatch(g["kind"]):
                census["other_group_kind"] += 1
                continue
            if not isinstance(piece, str) or not piece.strip():
                census["missing_piece"] += 1
                continue
            signs = g["signs"]
            if len(signs) < 6:
                census["short_group"] += 1
                continue
            labels = tuple(label(s["label"]) for s in signs)
            addresses = [joins(s, piece, g["kind"], ix) for s in signs]
            statuses.update(a[2] for a in addresses)
            cells = tuple(a[0] for a in addresses)
            legal = starts(labels, cells)
            if not legal:
                census["no_eligible_window"] += 1
                continue
            k = mask_address(piece, line, gi, legal)
            kept.append(
                dict(
                    id="og-" + rank("obimd-gap-id-v1", piece, line, gi),
                    piece=piece,
                    line=line,
                    group=gi,
                    kind=g["kind"],
                    positions=len(signs),
                    mask_start=k,
                    labels=labels,
                    readings=tuple(s["char"] for s in signs),
                    cells=cells,
                    glyph_ids=tuple(s["glyph_id"] for s in signs),
                    parquet_rows=tuple(a[1] for a in addresses),
                    eligible_windows=len(legal),
                )
            )
            census["included_groups"] += 1
    kept.sort(key=lambda r: (r["piece"].encode(), r["line"], r["group"]))
    d.require(len(kept) == len({r["id"] for r in kept}), "Duplicate group ID")
    return kept, census, statuses


def visibility(r):
    k = r["mask_start"]
    return r["cells"][:k] + (None, None) + r["cells"][k + 2 :]


def partition(kept):
    components = Components()
    signatures = defaultdict(dict)
    repeats = Counter()
    for r in kept:
        piece = r["piece"]
        components.root(piece)
        keys = {"image": r["cells"], "masked_source": (r["mask_start"], visibility(r))}
        if substantial(r["labels"]):
            keys["transcription"] = r["labels"]
        for kind, key in keys.items():
            other = signatures[kind].setdefault(key, piece)
            if other != piece:
                repeats[kind] += 1
                components.join(piece, other)
    for r in kept:
        r["component"] = components.root(r["piece"])
        r["split"] = split_of(r["component"])
    return repeats


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_gzip(path, records):
    with path.open("wb") as dest, gzip.GzipFile(
        fileobj=dest, mode="wb", filename="", mtime=0
    ) as out:
        for raw in records:
            out.write(raw)


def inspect_splits(kept):
    attrs = defaultdict(lambda: defaultdict(set))
    crops = defaultdict(set)
    for r in kept:
        s = r["split"]
        for key, val in (
            ("piece", r["piece"]),
            ("component", r["component"]),
            ("full_labels", r["labels"]),
            ("full_image", r["cells"]),
            ("masked", (r["mask_start"], visibility(r))),
        ):
            attrs[s][key].add(val)
        if substantial(r["labels"]):
            attrs[s]["substantive_labels"].add(r["labels"])
        crops[s].update(v for v in r["cells"] if v is not None)
    pairs = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        pair = {
            k: len(attrs[a][k] & attrs[b][k])
            for k in (
                "piece",
                "component",
                "full_labels",
                "substantive_labels",
                "full_image",
                "masked",
            )
        }
        d.require(
            all(n == 0 for k, n in pair.items() if k != "full_labels"),
            "Cross-split source/component collision",
        )
        pair["distinct_reused_64px_crops"] = len(crops[a] & crops[b])
        pairs[a + "_" + b] = pair
    return pairs


def train_catalog(kept):
    out = {}
    for r in kept:
        if r["split"] != "train":
            continue
        for i, (sign_id, c, h) in enumerate(
            zip(r["labels"], r["readings"], r["cells"], strict=True)
        ):
            if sign_id is None or h is None:
                continue
            if sign_id not in out:
                out[sign_id] = dict(
                    id=r["id"],
                    piece=r["piece"],
                    line=r["line"],
                    group=r["group"],
                    position=i,
                    glyph_id=r["glyph_ids"][i],
                    parquet_row=r["parquet_rows"][i],
                    bits_sha256=h,
                    reading=c,
                    reading_type=reading_type(c),
                    occurrences=0,
                    imaged_readings=Counter(),
                    missing_readings=0,
                )
            item = out[sign_id]
            item["occurrences"] += 1
            if c is None:
                item["missing_readings"] += 1
            else:
                item["imaged_readings"][c] += 1
    return dict(sorted(out.items()))


def emit(stage, kept, pool, split, catalog):
    groups = [r for r in kept if r["split"] == split]
    fields = ("id", "piece", "group", "line", "component", "positions", "mask_start")
    srcs, refs = [], []
    full, visible = set(), set()
    seen_png = set()
    labels = set()
    gaps = Counter()
    targets = Counter()
    known = Counter()
    target_types = Counter()
    with ZipFile(stage / (split + ".sources.zip"), "w") as archive:
        for r in groups:
            k = r["mask_start"]
            chips = visibility(r)
            inp = d.pixels(tuple(pool[h] if h else None for h in chips), k)
            restored, mask = d.decode(inp)
            d.require(
                mask == k
                and tuple(d.digest(b) if b else None for b in restored) == chips,
                "Input decode failed",
            )
            png_hash = d.digest(inp)
            if png_hash not in seen_png:
                archive.writestr(ZipInfo(png_hash + ".png"), inp)
                seen_png.add(png_hash)
            target = r["labels"][k : k + 2]
            d.require(all(target) and all(r["cells"][k : k + 2]), "Bad hidden pair")
            targets.update(target)
            target_types.update(map(reading_type, r["readings"][k : k + 2]))
            known[sum(sign_id in catalog for sign_id in target)] += 1
            labels.update(sign_id for sign_id in r["labels"] if sign_id is not None)
            gaps.update(
                dict(
                    missing_image=sum(h is None for h in r["cells"]),
                    missing_label=sum(sign_id is None for sign_id in r["labels"]),
                    missing_reading=sum(v is None for v in r["readings"]),
                )
            )
            srcs.append(
                {
                    **{key: r[key] for key in fields},
                    "cells": chips,
                    "png_sha256": png_hash,
                    "member": png_hash + ".png",
                }
            )
            refs.append(
                {
                    key: v
                    for key, v in r.items()
                    if key not in ("split", "eligible_windows")
                }
            )
            visible.update(h for h in chips if h is not None)
            full.update(h for h in r["cells"] if h is not None)
    for name, values in (("sources", srcs), ("labels", refs)):
        write_gzip(
            stage / (split + "." + name + ".jsonl.gz"),
            (d.compact(v) + b"\n" for v in values),
        )
    for name, keys in (("visible", visible), ("extra", full - visible)):
        write_gzip(
            stage / (split + "." + name + ".bits.gz"), (pool[h] for h in sorted(keys))
        )
    return dict(
        groups=len(groups),
        pieces=len({r["piece"] for r in groups}),
        components=len({r["component"] for r in groups}),
        positions=sum(r["positions"] for r in groups),
        max_positions=max((r["positions"] for r in groups), default=0),
        eligible_windows=sum(r["eligible_windows"] for r in groups),
        hidden_positions=2 * len(groups),
        unique_full_line_native_ids=len(labels),
        unique_target_ids=len(targets),
        unique_visible_crops=len(visible),
        unique_all_crops=len(full),
        unique_source_pngs=len(seen_png),
        unknowns=gaps,
        hidden_reading_categories=target_types,
        train_addressed_labels_in_pair=known,
        target_slots_oov=sum(
            n for sign_id, n in targets.items() if sign_id not in catalog
        ),
        distinct_oov_target_labels=len(set(targets) - catalog.keys()),
    )


def prepare():
    for path, h in {**PINS, d.PROTOCOL: d.PROTOCOL_SHA}.items():
        d.require(d.file_hash(path) == h, "Bound input changed " + str(path))
    ix, pool, raw_stats = images()
    kept, census, statuses = records(ix)
    del ix
    edges = partition(kept)
    overlaps = inspect_splits(kept)
    catalog = train_catalog(kept)
    d.PRIVATE.mkdir(parents=True, exist_ok=True)
    d.PUBLIC.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=d.PRIVATE) as name:
        stage = Path(name)
        write_json(stage / "train.exemplars.json", catalog)
        stats = {s: emit(stage, kept, pool, s, catalog) for s in d.SPLITS}
        families = Counter(r["component"] for r in kept)
        ambiguity = Counter(r["bits_sha256"] for r in catalog.values())
        info = dict(
            protocol_sha256=d.PROTOCOL_SHA,
            api_sha256=d.file_hash(Path(d.__file__)),
            builder_sha256=d.file_hash(Path(__file__)),
            originals={str(p.relative_to(d.ROOT)): h for p, h in PINS.items()},
            raw=raw_stats,
            groups=census,
            eligible_length_join_statuses=statuses,
            repeat_groups_on_other_piece=edges,
            cross_split=overlaps,
            largest_component_groups=max(families.values(), default=0),
            train_exemplar_labels=len(catalog),
            train_exemplar_distinct_bits=len(ambiguity),
            train_exemplar_bitmaps_assigned_multiple_labels=sum(
                n > 1 for n in ambiguity.values()
            ),
            splits=stats,
            files={p.name: d.file_hash(p) for p in sorted(stage.iterdir())},
        )
        write_json(stage / "preparation.json", info)
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            private = p.name.startswith(("dev.", "test.")) and (
                ".labels." in p.name or ".extra." in p.name
            )
            path = (d.PRIVATE if private else d.PUBLIC) / p.name
            if path.exists():
                d.require(
                    d.file_hash(path) == d.file_hash(p),
                    "Different previous file: " + path.name,
                )
            else:
                p.replace(path)
    print(
        {s: stats[s]["groups"] for s in d.SPLITS},
        len(catalog),
        d.file_hash(d.RECEIPT),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
