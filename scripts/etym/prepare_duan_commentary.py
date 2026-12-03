"""Prepare authentic Duan note/lemma links and separately load pictures and references."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from ilm.visual_lm.duan_page import (
    CELL,
    MAX_CLAUSE,
    MAX_CLAUSES,
    MAX_NOTE,
    tile_key,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/ilm_etym/zh/shuowen_duan_notes.jsonl.gz"
SOURCE_HASH = "6588a4c0d914e84cade347733cbe41e6ed737c76208ea03f5e594359b679e3f7"
PROTOCOL = ROOT / "references/duan_pictured_commentary_protocol.md"
REG_HASH = "d5d2f3de4359b9ca64840f09092dd92a406234ff8dec76fafc05f76d5dd9a9e5"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_HASH = "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"
FACE = 3
PUBLIC = ROOT / "references/evidence/duan_commentary"
RECEIPT = PUBLIC / "preparation.json"
SPLITS = ("train", "dev", "test", "demo")


def hashfile(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_of(head):
    if head == "言":
        return "demo"
    bucket = (
        int.from_bytes(
            sha256(("duan-pictured-v1|" + head).encode()).digest()[:8], "big"
        )
        % 10
    )
    return "train" if bucket < 8 else "dev" if bucket == 8 else "test"


def normalize(text):
    return "".join((text or "").split())


def line(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def write_gzip(path, lines):
    with path.open("wb") as out, gzip.GzipFile(
        filename="", fileobj=out, mode="wb", mtime=0
    ) as z:
        for b in lines:
            z.write(b)


def read_rows(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def make_palette(rows):
    freq = {"clause": Counter(), "note": Counter()}
    for r in rows:
        for c, q in r["pairs"]:
            freq["clause"].update(c)
            freq["note"].update(q)
    chars = set(freq["clause"]) | set(freq["note"])
    with TTFont(FONT, fontNumber=FACE) as f:
        if f["name"].getDebugName(4) != "Noto Sans CJK TC":
            raise ValueError("Unexpected font face")
        cmap = f.getBestCmap()
    font = ImageFont.truetype(
        str(FONT), 26, index=FACE, layout_engine=ImageFont.Layout.BASIC
    )
    keys, bank, missing = {}, {}, {}
    for ch in sorted(chars):
        if ord(ch) not in cmap:
            missing[ch] = "absent_from_cmap"
            continue
        # One em cell with shared baseline; shift only ink that would be clipped.
        tile = Image.new("L", (CELL, CELL))
        draw = ImageDraw.Draw(tile)
        x, y = 16, 25
        left, top, right, bottom = draw.textbbox((x, y), ch, font=font, anchor="ms")
        if right - left > CELL or bottom - top > CELL:
            missing[ch] = "exceeds_cell"
            continue
        x += max(0, -left) - max(0, right - CELL)
        y += max(0, -top) - max(0, bottom - CELL)
        draw.text((x, y), ch, font=font, anchor="ms", fill=255)
        if not tile.getbbox():
            missing[ch] = "empty_ink"
            continue
        blob = tile.tobytes()
        key = tile_key(blob)
        if key in bank and bank[key] != blob:
            raise ValueError("Tile digest collision")
        bank[key] = blob
        keys[ch] = key
    order = sorted(bank)
    index = {k: i for i, k in enumerate(order)}
    codes = {ch: index[k] for ch, k in keys.items()}
    losses = [
        dict(
            codepoint=f"U+{ord(ch):04X}",
            cause=missing[ch],
            clause=freq["clause"][ch],
            note=freq["note"][ch],
        )
        for ch in sorted(missing)
    ]
    coverage = dict(
        input_codepoints=len(chars),
        supported_codepoints=len(keys),
        unique_supported_images=len(bank),
        missing_codepoints=len(missing),
        missing_by_reason=dict(Counter(missing.values())),
        **{
            k: dict(
                codepoints=len(v),
                occurrences=v.total(),
                missing_occurrences=sum(v[ch] for ch in missing),
                missing_distinct=len(set(v) & set(missing)),
            )
            for k, v in freq.items()
        },
    )
    return codes, [bank[k] for k in order], coverage, losses


def rendered(text, codes):
    try:
        return tuple(codes[c] for c in text)
    except KeyError:
        return None


def cross_masks(rows, codes):
    texts, inks = defaultdict(int), defaultdict(int)
    for row in rows:
        bit = 1 << SPLITS.index(row["split"])
        for clause, q in row["pairs"]:
            if clause and q:
                texts[q] |= bit
                if len(q) <= MAX_NOTE:
                    seq = rendered(q, codes)
                    if seq is not None:
                        inks[seq] |= bit
    return {t for t, b in texts.items() if b.bit_count() > 1}, {
        q for q, b in inks.items() if b.bit_count() > 1
    }


def literal(clause, note):
    return any(
        note[i : i + len(clause)] == clause for i in range(len(note) - len(clause) + 1)
    )


def screen(row, codes, cross_text, cross_ink, counts):
    pairs = row["pairs"]
    counts["source_entries"] += 1
    counts["source_links"] += len(pairs)
    for clause, query in pairs:
        for name, value, bound in (
            ("clause", clause, MAX_CLAUSE),
            ("note", query, MAX_NOTE),
        ):
            counts["raw_empty_" + name] += not value
            counts["raw_overlong_" + name] += len(value) > bound
            counts["raw_unsupported_" + name] += any(c not in codes for c in value)
    clauses, addresses, origins = [], {}, []
    for ordinal, (text, _) in enumerate(pairs):
        if not text:
            continue
        if len(text) > MAX_CLAUSE:
            return None, "overlong_clause"
        seq = rendered(text, codes)
        if seq is None:
            return None, "unsupported_clause"
        if seq not in addresses:
            addresses[seq] = len(clauses)
            clauses.append(seq)
            origins.append(ordinal)
    if len(clauses) > MAX_CLAUSES:
        return None, "over_many_clauses"
    if len(clauses) < 2:
        return None, "fewer_than_two_visible_clauses"
    counts["duplicate_clause_occurrences_on_candidate_pages"] += sum(
        bool(c) for c, _ in pairs
    ) - len(clauses)
    pending = []
    choices = defaultdict(set)
    for ordinal, (c, q) in enumerate(pairs):
        if not c:
            counts["links_empty_clause"] += 1
        elif not q:
            counts["links_empty_note"] += 1
        elif len(q) > MAX_NOTE:
            counts["links_overlong_note"] += 1
        else:
            seq = rendered(q, codes)
            if seq is None:
                counts["links_unsupported_note"] += 1
            else:
                target = addresses[rendered(c, codes)]
                choices[seq].add(target)
                pending.append((ordinal, seq, q, c, target))
    notes = []
    for ordinal, seq, q, c, target in pending:
        if len(choices[seq]) != 1:
            counts["links_ambiguous_within_page"] += 1
        elif row["split"] != "demo" and q in cross_text:
            counts["links_exact_text_in_other_split"] += 1
        elif row["split"] != "demo" and seq in cross_ink:
            counts["links_exact_ink_in_other_split"] += 1
        else:
            is_literal = literal(clauses[target], seq)
            notes.append(
                dict(
                    ordinal=ordinal,
                    query=seq,
                    target=target,
                    literal=is_literal,
                    text_literal=c in q,
                )
            )
    if len({n["target"] for n in notes}) < 2:
        counts["otherwise_eligible_notes_lost_with_page"] += len(notes)
        return None, "fewer_than_two_answered_clauses"
    return dict(
        id=row["id"],
        char=row["char"],
        raw_row=row["raw_row"],
        clauses=clauses,
        clause_ordinals=origins,
        notes=notes,
    ), None


def write_split(dst, split, rows):
    sources, refs = [], []
    for r in rows:
        source = dict(
            id=r["id"],
            char=r["char"],
            raw_row=r["raw_row"],
            clauses=r["clauses"],
            clause_ordinals=r["clause_ordinals"],
            notes=[],
        )
        ref = dict(id=r["id"], char=r["char"], notes=[])
        for n in r["notes"]:
            ident = r["id"] + "/note/" + str(n["ordinal"])
            source["notes"].append(dict(id=ident, query=n["query"]))
            ref["notes"].append(
                dict(id=ident, target=n["target"], literal=n["literal"])
            )
        sources.append(source)
        refs.append(ref)
    for kind, records in (("sources", sources), ("references", refs)):
        write_gzip(dst / f"{split}.{kind}.jsonl.gz", (line(r) for r in records))


def build(dst):
    start = monotonic()
    for path, h in ((SOURCE, SOURCE_HASH), (FONT, FONT_HASH), (PROTOCOL, REG_HASH)):
        if hashfile(path) != h:
            raise ValueError(f"Changed input {path}")
    rows = [
        dict(
            id="duan/" + str(r["id"]),
            char=r["char"],
            split=split_of(r["char"]),
            raw_row=i,
            pairs=[(normalize(n["text"]), normalize(n["note"])) for n in r["notes"]],
        )
        for i, r in enumerate(read_rows(SOURCE))
    ]
    if (
        len(rows) != 9355
        or len({r["id"] for r in rows}) != len(rows)
        or not all(r["char"] for r in rows)
    ):
        raise ValueError("Invalid raw Duan identities")
    codes, bank, coverage, losses = make_palette(rows)
    cross_text, cross_ink = cross_masks(rows, codes)
    counts = {s: Counter() for s in SPLITS}
    admitted = {s: [] for s in SPLITS}
    excluded = []
    for r in rows:
        split = r["split"]
        result, reason = screen(r, codes, cross_text, cross_ink, counts[split])
        if reason:
            counts[split]["excluded_" + reason] += 1
            excluded.append(
                dict(id=r["id"], raw_row=r["raw_row"], split=split, reason=reason)
            )
        else:
            admitted[split].append(result)
    heads, qs, cs, pages, text_cs = {}, {}, {}, {}, {}
    for split, entries in admitted.items():
        heads[split] = {r["char"] for r in entries}
        qs[split] = {n["query"] for r in entries for n in r["notes"]}
        cs[split] = {c for r in entries for c in r["clauses"]}
        pages[split] = {tuple(r["clauses"]) for r in entries}
        text_cs[split] = {
            c for r in entries for c, _ in rows[r["raw_row"]]["pairs"] if c
        }
        notes = [n for r in entries for n in r["notes"]]
        counts[split].update(
            entries=len(entries),
            headwords=len(heads[split]),
            notes=len(notes),
            distinct_notes=len(qs[split]),
            distinct_retained_tiles=len(
                {k for seq in qs[split] | cs[split] for k in seq}
            ),
            clauses=sum(len(r["clauses"]) for r in entries),
            distinct_clauses=len(cs[split]),
            answered_clauses=sum(
                len({n["target"] for n in r["notes"]}) for r in entries
            ),
            literal=sum(n["literal"] for n in notes),
            nonliteral=sum(not n["literal"] for n in notes),
            literal_text_ink_disagreements=sum(
                n["literal"] != n["text_literal"] for n in notes
            ),
        )
        write_split(dst, split, entries)
    overlaps = {}
    for a, b in combinations(SPLITS, 2):
        overlap = dict(
            headwords=len(heads[a] & heads[b]),
            notes=len(qs[a] & qs[b]),
            clauses=len(cs[a] & cs[b]),
            clause_texts=len(text_cs[a] & text_cs[b]),
            ordered_clause_pages=len(pages[a] & pages[b]),
        )
        if overlap["headwords"] or overlap["notes"]:
            raise ValueError("Cross-split leakage in retained headwords or note pixels")
        overlaps[a + "__" + b] = overlap
    write_gzip(dst / "palette.bin.gz", bank)
    write_gzip(dst / "excluded_entries.jsonl.gz", (line(r) for r in excluded))
    write_gzip(dst / "font_exclusions.jsonl.gz", (line(r) for r in losses))
    files = {p.name: hashfile(p) for p in sorted(dst.iterdir())}
    return dict(
        protocol_sha256=REG_HASH,
        source_sha256=SOURCE_HASH,
        raw_records=len(rows),
        files=files,
        registered_limits=dict(
            max_clauses=MAX_CLAUSES,
            max_clause_glyphs=MAX_CLAUSE,
            max_note_glyphs=MAX_NOTE,
            min_distinct_visible_clauses=2,
            min_distinct_answered_clauses=2,
        ),
        font=dict(
            name="Noto Sans CJK TC",
            font_file=FONT.name,
            sha256=FONT_HASH,
            face_index=FACE,
            pixels=26,
        ),
        source=str(SOURCE.relative_to(ROOT)),
        source_card="datasets/ilm_etym/README.md",
        attribution="Xu Shen, Shuowen Jiezi; Duan Yucai, Shuowen Jiezi Zhu (1815). Transcription from shuowen.org, Apache-2.0 data; historical text in the public domain.",
        raw_row_base=0,
        raw_note_ordinal_base=0,
        coverage=coverage,
        split_counts=counts,
        shared_notes_excluded=dict(
            distinct_normalized_texts=len(cross_text),
            distinct_renderable_images=len(cross_ink),
        ),
        shared_notes_scope="Check all nonempty linked records before entry admission. Remove cross-split notes from every experimental split. The reserved headword retains its own renderable unambiguous links solely for demonstration.",
        retained_overlap=overlaps,
        eligibility=dict(
            train_dev_test_nonempty=all(admitted[s] for s in SPLITS[:3]),
            demo_available=bool(admitted["demo"]),
            all_admitted_meet_page_bounds=True,
            model_decision="unmeasured",
        ),
        seconds=monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _split(name):
    if name == "development":
        return "dev"
    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}")
    return name


def _bound(name):
    meta = json.loads(RECEIPT.read_bytes())
    path = PUBLIC / name
    if hashfile(path) != meta["files"][name]:
        raise ValueError(f"Changed prepared file: {name}")
    return path


@lru_cache(maxsize=1)
def _palette():
    with gzip.open(_bound("palette.bin.gz"), "rb") as f:
        keys = []
        result = {}
        for blob in iter(lambda: f.read(CELL**2), b""):
            k = tile_key(blob)
            if k in result:
                raise ValueError("Duplicate palette tile")
            keys.append(k)
            result[k] = blob
    return tuple(keys), result


def load_palette():
    return _palette()[1].copy()


def inputs(split):
    """Read sealed source images and note IDs only; char is provenance metadata."""
    keys = _palette()[0]
    for r in read_rows(_bound(_split(split) + ".sources.jsonl.gz")):
        yield dict(
            id=r["id"],
            char=r["char"],
            clauses=[tuple(keys[i] for i in c) for c in r["clauses"]],
            notes=[
                dict(id=n["id"], query=tuple(keys[i] for i in n["query"]))
                for n in r["notes"]
            ],
        )


def references(split):
    yield from read_rows(_bound(_split(split) + ".references.jsonl.gz"))


def load(split):
    for s, r in zip(inputs(split), references(split), strict=True):
        if (s["id"], s["char"]) != (r["id"], r["char"]):
            raise ValueError("Source and reference entries differ")
        for n, a in zip(s["notes"], r["notes"], strict=True):
            if a["id"] != n["id"] or not 0 <= a["target"] < len(s["clauses"]):
                raise ValueError("Source and reference notes differ")
            n.update(target=a["target"], literal=a["literal"])
        yield s


def run():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU core")
    if PUBLIC.exists():
        if not RECEIPT.exists():
            raise FileExistsError("Destination exists without its receipt")
        for name in json.loads(RECEIPT.read_bytes())["files"]:
            _bound(name)
        return
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        dst = Path(tmp) / "release"
        dst.mkdir()
        meta = build(dst)
        (dst / RECEIPT.name).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
        )
        dst.rename(PUBLIC)
    print(
        {k: (v["entries"], v["notes"]) for k, v in meta["split_counts"].items()},
        flush=True,
    )


if __name__ == "__main__":
    run()
