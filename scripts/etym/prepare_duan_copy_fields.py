"""Prepare pictured Shuowen spelling fields for every retained train/dev lemma.

Run on one CPU with python -m scripts.etym.prepare_duan_copy_fields.
sources(split) returns (ordered clause dictionaries, addressed ink palette).
An unavailable field is () and its physical representation is one white cell.
"""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from PIL import Image

from ilm.visual_lm import duan_page as page
from scripts import run_duan_glyph_writer as optical
from scripts.etym import duan_pronunciation_sources as parser
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_glyph import png

PUBLIC = data.ROOT / "references/evidence/duan_copy_fields"
RECEIPT = PUBLIC / "preparation.json"
DICTIONARY = parser.ZH / "shuowen.jsonl.gz"
PROTOCOL = data.ROOT / "references/duan_spelling_program_protocol.md"
SPLITS = ("train", "dev")
STATUS = ("available", "missing", "ambiguous", "unsupported")
# Receipt and parser were frozen before the spelling-copy comparison.
PINS = {
    PROTOCOL: "b5a26af8a0c532441f9a2c096a4ac93670ef49f1181c2018f22054a3028c304d",
    DICTIONARY: "862a8878b3af0247e29403c21030c121582e738d875b759048ed5c8bfd2ba944",
    Path(
        parser.__file__
    ): "8df2d2ca5a6de8924c6ded3c8f8cb1a731541446c6480d412cb194c34175e07f",
    data.RECEIPT: "10a432c8d8a15eda84add8adab0b73080275ee5c9bb58376ceaa76c39f09a1fa",
    data.FONT: data.FONT_HASH,
}


def disposition(options, keys):
    if not options:
        return "missing", ()
    if len(options) > 1:
        return "ambiguous", ()
    pair = next(iter(options))
    if not all(c in keys for c in pair):
        return "unsupported", ()
    return "available", tuple(keys[c] for c in pair)


def successors(heads):
    unique = list(dict.fromkeys(heads))
    if len(unique) < 2:
        raise ValueError("Exchange requires at least two distinct headwords")
    return dict(zip(unique, unique[1:] + unique[:1], strict=True))


def pictured_fields(headwords):
    field_index = parser.source_index(DICTIONARY, headwords)
    singles = sorted(
        {next(iter(opts)) for opts in field_index.values() if len(opts) == 1}
    )
    codes, bank, _, losses = data.make_palette([{"pairs": [(s, "") for s in singles]}])
    keys = {ch: page.tile_key(bank[i]) for ch, i in codes.items()}
    palette = {page.tile_key(raw): raw for raw in bank}
    fields = {h: disposition(field_index[h], keys) for h in headwords}
    return fields, palette, losses


def field_for_headword(headword):
    """Render one external edition field; return (grayscale PIL image, status)."""
    if not isinstance(headword, str) or not headword:
        raise ValueError("Expected a nonempty dictionary headword")
    for path in (DICTIONARY, Path(parser.__file__), data.FONT):
        if data.hashfile(path) != PINS[path]:
            raise ValueError(f"Changed pinned source: {path}")
    fields, palette, _ = pictured_fields({headword})
    status, field = fields[headword]
    return render_field(field, palette), status


def render_field(field, palette):
    return page.pack_reply(field, palette) if field else Image.new("L", (32, 32), 255)


def read_field(raw):
    """Decode exactly two pictured glyphs, or a single white absence cell."""
    with Image.open(BytesIO(raw)) as im:
        if im.mode == "L" and im.size == (32, 32) and im.getextrema() == (255, 255):
            return (), {}
        if im.mode != "L" or im.size != (64, 32):
            raise ValueError("Invalid spelling image geometry")
        keys, tiles = page.read_reply(im)
        if len(keys) != 2:
            raise ValueError("Expected two nonempty pictured spelling cells")
        return keys, tiles


def _sources(split, directory, files):
    if split not in SPLITS:
        raise ValueError("Expected train or dev")
    ledger = directory / f"{split}.entries.jsonl.gz"
    archive = directory / "fields.zip"
    for p in (ledger, archive):
        if data.hashfile(p) != files[p.name]:
            raise ValueError(f"Changed spelling source: {p.name}")
    entries = list(data.read_rows(ledger))
    tiles = optical.select_tiles({i for e in entries for c in e["clauses"] for i in c})
    palette = {k: b for k, b in tiles.values()}
    fields = {}
    with ZipFile(archive) as z:
        for entry in entries:
            h = entry["field_png"]
            if h not in fields:
                raw = z.read(h + ".png")
                if sha256(raw).hexdigest() != h:
                    raise ValueError("Spelling PNG digest mismatch")
                field, ink = read_field(raw)
                fields[h] = field
                palette.update(ink)
            if (entry["field_status"] == "available") != bool(fields[h]):
                raise ValueError("Field availability disagrees with pixels")
    by_head = {e["headword"]: e for e in entries}
    rows = []
    for e in entries:
        if split == "dev":
            donor = by_head[e["donor_headword"]]
            exchanged = dict(
                donor_headword=donor["headword"],
                exchanged_field=fields[donor["field_png"]],
                exchanged_status=donor["field_status"],
                exchanged_png=donor["field_png"],
            )
        else:
            exchanged = {}
        for j, (clause, ordinal) in enumerate(
            zip(e["clauses"], e["clause_ordinals"], strict=True)
        ):
            rows.append(
                dict(
                    id=f"{e['id']}/clause/{j}",
                    entry_id=e["id"],
                    headword=e["headword"],
                    index=j,
                    ordinal=ordinal,
                    keys=tuple(tiles[i][0] for i in clause),
                    field=fields[e["field_png"]],
                    field_status=e["field_status"],
                    field_png=e["field_png"],
                    **exchanged,
                )
            )
    return rows, palette


def sources(split):
    """Read only the published lemma and spelling inputs for this split."""
    if split not in SPLITS:
        raise ValueError("Expected train or dev")
    if data.hashfile(data.RECEIPT) != PINS[data.RECEIPT]:
        raise ValueError("Changed parent palette receipt")
    return _sources(split, PUBLIC, json.loads(RECEIPT.read_bytes())["files"])


def build(dst):
    for path, expected in PINS.items():
        if data.hashfile(path) != expected:
            raise ValueError(f"Changed pinned source: {path}")
    rosters = {s: data._bound(f"{s}.sources.jsonl.gz") for s in SPLITS}
    # The original reader's source archive contains a query suffix. Only the
    # bytes BEFORE that suffix are JSON-decoded. The new ledgers omit it entirely.
    entries = {s: list(optical.held_prefixes(path)) for s, path in rosters.items()}
    heads = {s: {e["char"] for e in block} for s, block in entries.items()}
    if heads["train"] & heads["dev"]:
        raise ValueError("Training/development headword overlap")
    fields, palette, losses = pictured_fields(heads["train"] | heads["dev"])
    field_images = {}
    with ZipFile(dst / "fields.zip", "w") as z:
        for field in sorted({f for _, f in fields.values()}):
            raw = png(render_field(field, palette))
            h = sha256(raw).hexdigest()
            field_images[field] = h
            z.writestr(ZipInfo(h + ".png"), raw, compress_type=ZIP_STORED)

    exchange = successors(e["char"] for e in entries["dev"])
    coverage = {}
    for split, block in entries.items():
        result = []
        entry_counts, clause_counts, donor_counts = Counter(), Counter(), Counter()
        for e in block:
            head = e["char"]
            status, field = fields[head]
            row = dict(
                id=e["id"],
                headword=head,
                clauses=e["clauses"],
                clause_ordinals=e["clause_ordinals"],
                field_status=status,
                field_png=field_images[field],
            )
            if split == "dev":
                row["donor_headword"] = exchange[head]
                donor_counts[fields[exchange[head]][0]] += len(e["clauses"])
            result.append(row)
            entry_counts[status] += 1
            clause_counts[status] += len(e["clauses"])
        data.write_gzip(dst / f"{split}.entries.jsonl.gz", map(data.line, result))
        head_counts = Counter(fields[h][0] for h in heads[split])
        counts = dict(
            headwords=head_counts, entries=entry_counts, clauses=clause_counts
        )
        if split == "dev":
            counts["exchanged_clauses"] = donor_counts
        coverage[split] = {
            k: {name: count[name] for name in STATUS} for k, count in counts.items()
        }

    files = {p.name: data.hashfile(p) for p in sorted(dst.iterdir())}
    replay = {}
    for split, block in entries.items():
        rows, loaded = _sources(split, dst, files)
        seen = set()
        tiles = optical.select_tiles(
            {i for e in block for clause in e["clauses"] for i in clause}
        )
        expected = ((e, j, c) for e in block for j, c in enumerate(e["clauses"]))
        for r, (e, j, c) in zip(rows, expected, strict=True):
            head = e["char"]
            if (r["id"], r["headword"], r["ordinal"], r["keys"]) != (
                f"{e['id']}/clause/{j}",
                head,
                e["clause_ordinals"][j],
                tuple(tiles[i][0] for i in c),
            ):
                raise ValueError("Replayed source address or pictured lemma differs")
            for addressed_head, prefix in [(head, "field")] + (
                [(exchange[head], "exchanged")] if split == "dev" else []
            ):
                status, field = fields[addressed_head]
                actual = r["field" if prefix == "field" else "exchanged_field"]
                if r[prefix + "_status"] != status or actual != field:
                    raise ValueError("Replayed spelling differs from the joined field")
                if field not in seen:
                    physical = png(render_field(actual, loaded))
                    if field_images[field] != sha256(physical).hexdigest():
                        raise ValueError("Re-encoded spelling PNG differs")
                    if any(loaded[k] != palette[k] for k in field):
                        raise ValueError(
                            "Decoded glyph bytes differ from font-rendered ink"
                        )
                    seen.add(field)
        replay[split] = dict(
            lemma_addresses=len(rows),
            native_fields=len(rows),
            exchanged_fields=len(rows) if split == "dev" else 0,
            byte_exact_distinct_images=len(seen),
        )

    provenance = [
        PROTOCOL,
        DICTIONARY,
        data.RECEIPT,
        *rosters.values(),
        data._bound("palette.bin.gz"),
        Path(parser.__file__),
        Path(data.__file__),
        Path(optical.__file__),
        Path(page.__file__),
        Path(optical.cli.__file__),
        Path(__file__).resolve(),
    ]
    return dict(
        attribution="Xu Shen, Shuowen Jiezi, transmitted digital fanqie field from shuowen.org "
        "(Apache-2.0 data, historical text public domain). Duan Yucai commentary "
        "bank supplies retained entry and lemma positions.",
        source_card="datasets/ilm_etym/README.md",
        parser_registration="2347c972",
        source_sha256={
            str(p.relative_to(data.ROOT)): data.hashfile(p) for p in provenance
        },
        font=dict(
            name="Noto Sans CJK TC", face=data.FACE, size=26, sha256=data.FONT_HASH
        ),
        missing_spelling_codepoints=[r["codepoint"] for r in losses],
        exchange="Next distinct dev headword in first-occurrence order, cycling regardless of field availability.",
        coverage=coverage,
        replay=replay,
        files=files,
    )


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Pin preparation to one CPU")
    if PUBLIC.exists():
        for split in SPLITS:
            sources(split)
        return
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        dst = Path(tmp) / "release"
        dst.mkdir()
        receipt = build(dst)
        (dst / RECEIPT.name).write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        dst.rename(PUBLIC)
    print(json.dumps(receipt["coverage"]))


if __name__ == "__main__":
    main()
