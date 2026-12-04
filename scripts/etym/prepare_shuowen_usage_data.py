"""Project the prequalified Xu quotations into physically reversible source strips."""

from collections import Counter, defaultdict
import gzip
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile, ZipInfo

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from ilm.seal_gloss_ink import Ink

from scripts.etym import shuowen_usage_data as data
from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as old
from scripts.etym import qualify_shuowen_usage as qual
from scripts.prepare_seal_gloss_ink import FONTS, tile

CENSUS = "19a51ac8f9da0cb3f92b2ff30dc0139c9f74346ad91ea964748de0f7736e2194"


def glyphs(wanted):
    remaining = set(wanted)
    glyph_info = {}
    bank = {}
    for name, path, index, pin in FONTS:
        codh.checked_file(Path(path), pin)
        font = ImageFont.truetype(
            path, 26, index=index, layout_engine=ImageFont.Layout.BASIC
        )
        tofu = {tile(font, "\U0010ffff"), tile(font, "\ufffd")}
        with TTFont(path, fontNumber=index, lazy=True) as tt:
            cmap = tt.getBestCmap()
            for ch in sorted(remaining):
                glyph = cmap.get(ord(ch), ".notdef")
                if not tt.getGlyphID(glyph):
                    continue
                raw = tile(font, ch)
                if raw is None or raw in tofu:
                    continue
                k = codh.digest(raw)
                codh.check(
                    k != data.MASK_KEY and bank.setdefault(k, raw) == raw,
                    "Physical key collision",
                )
                glyph_info[ch] = dict(
                    key=k, face=name, glyph=glyph, gid=tt.getGlyphID(glyph)
                )
                remaining.remove(ch)
    return glyph_info, bank


def encode(keys, bank):
    out = Image.new("L", (data.CELL * len(keys), data.CELL))
    for i, k in enumerate(keys):
        raw = data.MASK_TILE if k == data.MASK_KEY else bank[k]
        out.paste(
            Image.frombytes("L", (data.CELL, data.CELL), raw.translate(data.INVERT)),
            (i * data.CELL, 0),
        )
    b = BytesIO()
    out.save(b, format="PNG", compress_level=6, optimize=False)
    return b.getvalue(), codh.digest(
        out.width.to_bytes(4, "big") + out.height.to_bytes(4, "big") + out.tobytes()
    )


def prepare(dest, private):
    start = time.perf_counter()
    codh.checked_file(qual.OUT / "census.json", CENSUS)
    census = json.loads((qual.OUT / "census.json").read_bytes())
    codh.checked_file(qual.PRIVATE / "qualifying.jsonl.gz", census["private_sha256"])
    codh.checked_file(qual.OUT / "addresses.jsonl.gz", census["addresses_sha256"])
    rows = old.read_jsonl(qual.PRIVATE / "qualifying.jsonl.gz")
    addresses = old.read_jsonl(qual.OUT / "addresses.jsonl.gz")
    selected = {s: {} for s in data.COUNTS}
    for r, a in zip(rows, addresses, strict=True):
        codh.check(
            r["id"] == a["id"]
            and r["group"] == a["group"]
            and r["start"] == a["start"]
            and codh.digest(r["quote"].encode()) == a["quote_sha256"],
            "Detached quotation",
        )
        if r["split"] in selected:
            selected[r["split"]].setdefault(r["group"], r)
    chars = {
        c
        for block in selected.values()
        for r in block.values()
        for c in r["quote"]
        if c != r["head"]
    }
    records, bank = glyphs(chars)
    target_painter = Ink.load(
        expected_sha256="dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae"
    )
    shared = chars & target_painter.keys.keys()
    for c in shared:
        k = target_painter.keys[c]
        codh.check(
            records[c]["key"] == k and bank[k] == target_painter.palette[k],
            "Source glyph and target painter disagree",
        )

    readings = defaultdict(list)
    for c, info in records.items():
        readings[info["key"]].append(c)
    fit = {r["id"]: r for r in old.train()}
    targets = {}
    all_pngs = set()
    by_split = {}
    strips = {}
    split_keys = {}
    split_heads = {}
    stats = {}
    with codh.crop_archive() as load, ZipFile(dest / "contexts.zip", "x") as z:
        for s, block in selected.items():
            projection = []
            refs = []
            keys_in_split = set()
            head_hashes = set()
            surfaces = set()
            pngs = set()
            for i, r in enumerate(block.values()):
                body = r["quote"]
                head = r["head"]
                j = r["head_offset"] - r["start"]
                codh.check(
                    body.count(head) == 1 and body[j] == head, "Wrong mask position"
                )
                visible = body[:j] + body[j + 1 :]
                missing = sorted(set(visible) - records.keys())
                ambiguous = sorted(
                    {
                        c
                        for c in visible
                        if c in records and len(readings[records[c]["key"]]) > 1
                    }
                )
                context = None
                surface = None
                if not missing and not ambiguous:
                    keys = tuple(
                        data.MASK_KEY if c == head else records[c]["key"] for c in body
                    )
                    png, surface = encode(keys, bank)
                    restored = data.read_context(png)
                    reconstructed = "".join(
                        head if k == data.MASK_KEY else readings[k][0] for k in restored
                    )
                    codh.check(
                        restored == keys
                        and reconstructed == body
                        and restored.index(data.MASK_KEY) == j,
                        "Nonreversible rendering",
                    )
                    context = codh.digest(png)
                    keys_in_split.update(restored)
                    surfaces.add(surface)
                    pngs.add(context)
                    if context not in all_pngs:
                        z.writestr(ZipInfo(context + ".png"), png)
                        all_pngs.add(context)
                photo = load(r["id"])
                codh.check(
                    codh.digest(photo) == r["source_sha256"], "Detached original photo"
                )
                head_hashes.add(codh.digest(photo))
                row = dict(
                    id=r["id"],
                    group=r["group"],
                    split=s,
                    ordinal=i,
                    source=r["source_sha256"],
                    context=context,
                    context_pixels=surface,
                    cells=len(body),
                    status="available" if context else "unrenderable",
                    missing=missing,
                    ambiguous=ambiguous,
                )
                label = dict(
                    id=r["id"],
                    group=r["group"],
                    split=s,
                    ordinal=i,
                    source=row["source"],
                    context=context,
                    xu_id=r["xu_id"],
                    gloss=r["opening"],
                    radical=r["radical"],
                )
                if s == "fit":
                    orig = fit[r["id"]]
                    codh.check(
                        (orig["gloss"], orig["radical"])
                        == (label["gloss"], label["radical"]),
                        "Wrong FIT target",
                    )
                    row.update(gloss=orig["gloss"], radical=orig["radical"])
                else:
                    refs.append(label)
                projection.append(row)
            codh.check(len(projection) == data.COUNTS[s], "Family selection differs")
            qual.save_rows(
                dest / ("fit.jsonl.gz" if s == "fit" else f"{s}.sources.jsonl.gz"),
                projection,
            )
            if s != "fit":
                file = private / f"{s}.references.jsonl.gz"
                qual.save_rows(file, refs)
                targets[file.name] = codh.file_hash(file)
            by_split[s] = pngs
            strips[s] = surfaces
            split_keys[s] = keys_in_split
            split_heads[s] = head_hashes
            stats[s] = dict(
                rows=len(projection),
                available=sum(r["context"] is not None for r in projection),
                unique_context_pngs=len(pngs),
                unique_physical_contexts=len(surfaces),
                distinct_physical_keys=len(keys_in_split),
                min_cells=min(r["cells"] for r in projection),
                max_cells=max(r["cells"] for r in projection),
            )
    (dest / "glyphs.json").write_bytes(codh.dump(records) + b"\n")
    (dest / "tiles.bin.gz").write_bytes(
        gzip.compress(b"".join(bank[k] for k in sorted(bank)), mtime=0)
    )
    bindings = {
        str(p.relative_to(codh.ROOT)): codh.file_hash(p)
        for p in (
            qual.OUT.resolve() / "census.json",
            qual.OUT.resolve() / "addresses.jsonl.gz",
            qual.OUT.resolve() / "page_check.json",
            codh.ROOT / "references/shuowen_usage_data.md",
            codh.RECEIPT,
            old.RECEIPT,
            old.PUBLIC / "fit.jsonl.gz",
            old.PUBLIC / "dev.sources.jsonl.gz",
            old.PUBLIC / "test.sources.jsonl.gz",
            codh.ROOT / "scripts/prepare_seal_gloss_ink.py",
            codh.ROOT / "models/seal_gloss_ink/manifest.json",
            Path(__file__).resolve(),
        )
    }
    rec = dict(
        format="shuowen-usage-source-v1",
        bindings=bindings,
        private=targets,
        files={p.name: codh.file_hash(p) for p in dest.iterdir()},
        splits=stats,
        counts=data.COUNTS,
        source_chars=len(chars),
        source_tiles=len(bank),
        unavailable_chars=sorted(chars - records.keys()),
        mask_key=data.MASK_KEY,
        aliases={k: v for k, v in readings.items() if len(v) > 1},
        source_fonts={n: pin for n, _, _, pin in FONTS},
        by_face=dict(Counter(r["face"] for r in records.values())),
        held_only_source_keys={
            s: len(split_keys[s] - split_keys["fit"]) for s in ("dev", "test")
        },
        overlaps={
            a + "+" + b: dict(
                context_pngs=len(by_split[a] & by_split[b]),
                context_pixels=len(strips[a] & strips[b]),
                original_jpegs=len(split_heads[a] & split_heads[b]),
            )
            for a, b in combinations(data.COUNTS, 2)
        },
        shared_with_fit_target_painter=len(shared),
        shared_byte_disagreements=0,
        archive_sha256=codh.ZIP_SHA,
        seconds=time.perf_counter() - start,
        cpu=sorted(os.sched_getaffinity(0)),
    )
    (dest / "preparation.json").write_text(
        json.dumps(rec, indent=2, sort_keys=True) + "\n"
    )


def main():
    codh.check(
        not data.PUBLIC.exists() and not data.PRIVATE.exists(),
        "Preparation already exists",
    )
    with TemporaryDirectory(dir=data.PUBLIC.parent) as tmp, TemporaryDirectory(
        dir=data.PRIVATE.parent
    ) as labels:
        dest = Path(tmp) / "source"
        private = Path(labels) / "ref"
        dest.mkdir()
        private.mkdir(mode=0o700)
        prepare(dest, private)
        private.rename(data.PRIVATE)
        dest.rename(data.PUBLIC)
    print(codh.file_hash(data.RECEIPT))


if __name__ == "__main__":
    main()
