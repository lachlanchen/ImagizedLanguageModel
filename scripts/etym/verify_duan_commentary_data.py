"""Check the released passage/target addresses against the original edition and actual ink."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic

from PIL import Image, ImageDraw, ImageFont

from ilm.visual_lm import duan_page as codec
from scripts.etym import prepare_duan_commentary as data


def encoded(im):
    with BytesIO() as f:
        im.save(f, format="PNG")
        return f.getvalue()


def cells(raw):
    """Read actual PNGs by individual PIL crops, independently of the NumPy codec."""
    with Image.open(BytesIO(raw)) as im:
        groups, current = [], []
        for y in range(0, im.height, 32):
            line = im.crop((0, y, im.width, y + 32))
            if line.getextrema() == (127, 127):
                assert current
                groups.append(tuple(current))
                current = []
            else:
                for x in range(0, im.width, 32):
                    tile = line.crop((x, 0, x + 32, 32))
                    if tile.getextrema() != (255, 255):
                        current.append(
                            sha256(tile.tobytes().translate(INVERT)).hexdigest()
                        )
        assert current
        groups.append(tuple(current))
        return groups


INVERT = bytes(reversed(range(256)))


def verify():
    start = monotonic()
    if data.hashfile(data.SOURCE) != data.SOURCE_HASH:
        raise ValueError("Raw digest differs")
    raw = list(data.read_rows(data.SOURCE))
    by_id = {f"duan/{r['id']}": (i, r) for i, r in enumerate(raw)}

    def norm(text):
        return "".join((text or "").split())

    owners = defaultdict(set)
    for r in raw:
        for n in r["notes"]:
            if norm(n["text"]) and norm(n["note"]):
                owners[norm(n["note"])].add(data.split_of(r["char"]))
    pal = data.load_palette()
    font = ImageFont.truetype(
        str(data.FONT), 26, index=3, layout_engine=ImageFont.Layout.BASIC
    )

    @lru_cache(maxsize=16384)
    def key(ch):
        # Render on a larger grid first, then crop exactly the released cell.
        large = Image.new("L", (96, 96))
        draw = ImageDraw.Draw(large)
        left, top, right, bottom = draw.textbbox((48, 57), ch, font=font, anchor="ms")
        dx = max(0, 32 - left) - max(0, right - 64)
        dy = max(0, 32 - top) - max(0, bottom - 64)
        draw.text((48 + dx, 57 + dy), ch, font=font, fill=255, anchor="ms")
        ink = large.crop((32, 32, 64, 64)).tobytes()
        k = sha256(ink).hexdigest()
        assert pal[k] == ink
        return k

    counts = {}
    examples = {}
    seen = set()
    for split in data.SPLITS:
        c = Counter()
        prev = -1
        for e in data.load(split):
            number, r = by_id[e["id"]]
            assert (
                number > prev
                and r["char"] == e["char"]
                and data.split_of(r["char"]) == split
            )
            prev = number
            assert e["id"] not in seen
            seen.add(e["id"])
            clauses = []
            for n in r["notes"]:
                text = norm(n["text"])
                if text:
                    seq = tuple(map(key, text))
                    if seq not in clauses:
                        clauses.append(seq)
            assert (
                e["clauses"] == clauses
                and 2 <= len(clauses) <= 12
                and all(1 <= len(s) <= 96 for s in clauses)
            )
            ordinals = []
            answered = set()
            for n in e["notes"]:
                entry_id, ordinal = n["id"].split("/note/")
                assert entry_id == e["id"]
                pos = int(ordinal)
                ordinals.append(pos)
                src = r["notes"][pos]
                query = norm(src["note"])
                assert n["query"] == tuple(map(key, query)) and 1 <= len(query) <= 256
                target = tuple(map(key, norm(src["text"])))
                assert clauses[n["target"]] == target
                assert n["literal"] == any(
                    n["query"][k : k + len(target)] == target
                    for k in range(len(n["query"]))
                )
                if split != "demo":
                    assert owners[query] == {split}
                answered.add(n["target"])
            assert ordinals == sorted(set(ordinals)) and len(answered) >= 2
            if not c["entries"]:
                page = codec.pack_page(clauses, pal)
                blob = encoded(page)
                assert cells(blob) == clauses
                samples = []
                for n in e["notes"]:
                    note = encoded(codec.pack_note(n["query"], pal))
                    reply = encoded(codec.reply_from_page(page, n["target"]))
                    assert cells(note) == [n["query"]] and cells(reply) == [
                        clauses[n["target"]]
                    ]
                    samples.append(
                        dict(
                            note_sha256=sha256(note).hexdigest(),
                            reply_sha256=sha256(reply).hexdigest(),
                        )
                    )
                examples[split] = dict(
                    id=e["id"], page_sha256=sha256(blob).hexdigest(), notes=samples
                )
            c.update(entries=1, notes=len(e["notes"]), clauses=len(clauses))
        counts[split] = c
    exclusions = list(data.read_rows(data._bound("excluded_entries.jsonl.gz")))
    excluded = {r["id"] for r in exclusions}
    assert (
        len(excluded) == len(exclusions)
        and seen.isdisjoint(excluded)
        and seen | excluded == set(by_id)
    )
    result = dict(
        receipt_sha256=data.hashfile(data.RECEIPT),
        raw_sha256=data.SOURCE_HASH,
        builder_sha256=data.hashfile(Path(data.__file__)),
        codec_sha256=data.hashfile(Path(codec.__file__)),
        verifier_sha256=data.hashfile(Path(__file__)),
        raw_records=len(raw),
        excluded_entries=len(excluded),
        unique_reconstructed_text_tiles=key.cache_info().currsize,
        checked=counts,
        first_png_examples=examples,
        seconds=monotonic() - start,
    )
    dest = data.PUBLIC / "reconstruction.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        "Verified",
        sum(c["entries"] for c in counts.values()),
        "entries;",
        sum(c["notes"] for c in counts.values()),
        "authentic links.",
    )


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU")
    verify()
