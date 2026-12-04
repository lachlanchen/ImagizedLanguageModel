"""Bind original print locations to the public derivative requests, on one CPU."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import io
import json
from pathlib import Path
import re
import zipfile

import cv2
import fitz
import numpy as np
from PIL import Image

from ilm.visual_lm.word_strip import normalize_strip
from scripts.etym import affix_definition_data as data
from scripts.etym.dictionary_parts import RELEASE, canvas, read_json, typeface
from scripts.etym.prepare_reference_shelf import FILES, PRIVATE, PUBLIC as SHELF, gray
from scripts.etym.prepare_scan_words import first_line

PUB = data.PUBLIC.with_name("printed_derivative_heads")
WORK = data.PRIVATE.with_name("printed_derivative_heads")
PROTOCOL = data.ROOT / "references/printed_derivative_heads_protocol.md"
BOOKS = ("jin-root", "jin-affix", "ayto")
RAG = Path.home() / "Nutstore Files/Share/LLMRAG"
SCAN = data.PUBLIC.with_name("dictionary_parts_v1") / "scan_reader.json"


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def pdf(book):
    return Path.home() / "Downloads" / FILES[book]


def entries(book):
    if book == "ayto":
        return RAG / "word-origins-pdf2tex/json/entries.jsonl"
    return (
        RAG
        / "vocabulary-dictionaries-editorial-polish"
        / f"english-{book[4:]}-dictionary-jin"
        / "new-color-editorial-version/output/json/entries-editorial.jsonl"
    )


def png_bytes(array):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def fixed_write(archive, name, content):
    archive.writestr(zipfile.ZipInfo(name), content)


def ink_key(array):
    return data.digest(array.tobytes(order="C"))


def roster():
    files = {}
    for name in (
        "word_strip_training",
        "scan_test",
        "ayto_scan_test",
        "jin_fresh_readings",
        "jin_scan_readings",
        "ayto_scan_readings",
    ):
        p = PRIVATE / (name + ".npz")
        files[p.name] = data.sha(p)
    with np.load(PRIVATE / "word_strip_training.npz") as z:
        words, splits, books = z["words"], z["splits"], z["books"]
        ink = [ink_key(crop) for crop in z["ink"]]
    with np.load(PRIVATE / "scan_test.npz") as z:
        jin = z["words"]
        jin_pages = list(zip(z["books"].tolist(), z["pages"].tolist()))
        old_frames = [ink_key(normalize_strip(255 - im)) for im in z["direct"]]
    with np.load(PRIVATE / "ayto_scan_test.npz") as z:
        ayto, reserved = z["words"], z["reserved"]
        ayto_frames = [ink_key(im) for im in z["ink"]]
    for name, expected in [
        ("jin_fresh", words[splits == "test"]),
        ("jin_scan", jin),
        ("ayto_scan", ayto),
    ]:
        with np.load(PRIVATE / (name + "_readings.npz")) as z:
            data.check(
                np.array_equal(z["words"], expected), "Historical test order: " + name
            )
    real = words[splits == "train"].tolist()
    fresh = set(words[splits == "test"])
    held = fresh | set(jin) | set(reserved)
    parts = defaultdict(set)
    for r in read_json(RELEASE / "en.jsonl.gz"):
        parts[r["split"]].add(r["word"])
    data.check(not set(real) & held, "Real TRAIN contains a historical reservation")
    eligible = sorted(parts["train"] - held)
    rng = np.random.default_rng(261202)
    extra = rng.choice(eligible, size=min(10000, len(eligible)), replace=False)
    faces = [int(rng.integers(4)) for _ in extra]
    frames = defaultdict(set)
    for s, h in zip(splits, ink):
        if s in {"train", "test"}:
            frames["real_train" if s == "train" else "jin_fresh"].add(h)
    frames["jin_parts"].update(old_frames)
    frames["ayto_test"].update(ayto_frames)
    frames["synthetic_train"].update(
        ink_key(normalize_strip(255 - canvas(w, f))) for w, f in zip(extra, faces)
    )
    sets = dict(
        real_train=set(real),
        synthetic_train=set(extra),
        jin_fresh=fresh,
        jin_parts=set(jin),
        ayto_test=set(ayto),
        ayto_reserved=set(reserved),
        pictured_parts_train=parts["train"],
        pictured_parts_test=parts["test"],
    )
    old = json.loads(SCAN.read_bytes())
    data.check(
        (len(real), len(set(real)), len(extra), len(fresh), len(jin), len(ayto))
        == (
            old["real_train"],
            old["distinct_real_train"],
            old["synthetic"],
            old["jin_fresh"]["n"],
            old["jin_parts"]["n"],
            old["ayto"]["n"],
        ),
        "Historical count drift",
    )
    stats = dict(
        unique_spellings={k: len(v) for k, v in sets.items()},
        real_rows=len(real),
        synthetic_rows=len(extra),
        synthetic_eligible=len(eligible),
        real_order_sha256=data.digest(compact(real)),
        synthetic_order_faces_sha256=data.digest(
            compact(list(zip(extra.tolist(), faces)))
        ),
        private_npz_sha256=files,
        pictured_parts_sha256=data.sha(RELEASE / "en.jsonl.gz"),
        fonts_sha256={str(i): data.sha(typeface(i, True)[0]) for i in range(4)},
    )
    by_book = {
        book: [
            (w, s, key) for w, s, b, key in zip(words, splits, books, ink) if b == book
        ]
        for book in BOOKS[:2]
    }
    return sets, frames, stats, by_book, set(jin_pages), dict(zip(ayto, ayto_frames))


def jin_segment(image, box):
    height, width = image.shape
    x, y, x2, y2 = (np.asarray(box) * [width, height, width, height]).astype(int)
    left, top = max(0, x - 2), max(0, y - 1)
    region = image[top : y2 + 2, left : x2 + 2]
    crop = first_line(region)
    if crop is None:
        return None
    # first_line returns a slice of the original row stride.
    offset = crop.ctypes.data - region.ctypes.data
    dy, dx = divmod(offset, region.strides[0])
    data.check(dx == 0 and np.shares_memory(region, crop), "Non-source first line")
    top += dy
    return crop, list(map(int, (left, top, left + crop.shape[1], top + crop.shape[0])))


def inventory():
    return {"matches": 0, "rejects": Counter(), "valid": [], "selected": None}


def reject(hit, reason):
    if hit is not None:
        hit["rejects"][reason] += 1


def accept(hit, locator, crop, key, payload):
    raw = png_bytes(crop)
    address = dict(
        locator,
        png=data.digest(raw),
        normalized_sha256=key,
        width=crop.shape[1],
        height=crop.shape[0],
    )
    hit["valid"].append(address)
    if hit["selected"] is None:
        hit["selected"] = address
        payload[address["png"]] = raw


def collect_jin(book, wanted, prior, payload, pages):
    hits = defaultdict(inventory)
    counter = 0
    with fitz.open(pdf(book)) as doc, entries(book).open() as src:

        @lru_cache(maxsize=2)
        def page(n):
            return gray(doc[n - 1], 1600)

        for ordinal, row in enumerate(map(json.loads, src), 1):
            word = row.get("headword")
            hit = hits[word] if word in wanted else None
            if hit is not None:
                hit["matches"] += 1
            historic = bool(word and re.fullmatch("[a-z]{2,16}", word))
            if hit is None and not historic:
                continue
            if not row["cell_bboxes"] or not row["cell_bboxes"][0]:
                reject(hit, "missing_box")
                continue
            n, box = row["source_page"], row["cell_bboxes"][0]
            seg = jin_segment(page(n), box)
            if seg is None:
                reject(hit, "no_first_line")
                continue
            crop, rect = seg
            frame = normalize_strip(crop)
            if not frame.any():
                reject(hit, "no_normalized_ink")
                continue
            key = ink_key(frame)
            historical_index, split = None, None
            if historic:
                old_word, split, old_key = prior[counter]
                historical_index = counter
                data.check(
                    (word, key) == (old_word, old_key),
                    f"Historical {book} mismatch at {counter}",
                )
                counter += 1
                if split in ("train", "test"):
                    pages["real_train" if split == "train" else "jin_fresh"].add(
                        (book, n)
                    )
            if hit is None:
                continue
            lines = [
                s.strip() for s in (row["cells"][0] or "").splitlines() if s.strip()
            ]
            if (
                not lines
                or re.fullmatch(re.escape(word) + r"\s*[*＊]*", lines[0]) is None
            ):
                reject(hit, "ambiguous_editorial_line")
                continue
            loc = dict(
                entry=row["id"],
                ordinal=ordinal,
                page=n,
                box=box,
                pixel_box=rect,
                historical_book_index=historical_index,
                historical_split=split,
                editorial_stars=lines[0].count("*") + lines[0].count("＊"),
            )
            accept(hit, loc, crop, key, payload)
    data.check(counter == len(prior), "Incomplete historical replay for " + book)
    return hits


def ayto_crop(page, box):
    pix = page.get_pixmap(
        matrix=fitz.Matrix(3, 3),
        colorspace=fitz.csGRAY,
        clip=fitz.Rect(box),
        alpha=False,
    )
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def heading(spans, word):
    if not spans:
        return None
    i, j, first = spans[0]
    if first["text"].strip() != word:
        return None
    index = None
    if first["font"] == "Courier" and first["color"] == 0xFFFFFF and first["size"] <= 2:
        if len(spans) < 2:
            return None
        a = first["bbox"]
        index = dict(
            line=i,
            span=j,
            box=list(a),
            font=first["font"],
            size=first["size"],
            color=first["color"],
        )
        i, j, first = spans[1]
        b = first["bbox"]
        if abs(a[0] - b[0]) > 0.1 or min(a[3], b[3]) <= max(a[1], b[1]):
            return None
    if (
        first["text"].strip() != word
        or first["font"] != "Helvetica-Bold"
        or max(first["color"].to_bytes(3, "big")) >= 128
    ):
        return None
    return i, j, first, index


def collect_ayto(wanted, old_frames, payload, pages):
    requests = defaultdict(list)
    hits = defaultdict(inventory)
    with entries("ayto").open() as src:
        for ordinal, r in enumerate(map(json.loads, src), 1):
            w = r["headword"]
            if w not in wanted:
                continue
            hits[w]["matches"] += 1
            blocks = r.get("source_blocks") or []
            if (
                not blocks
                or not r["source_pages"]
                or blocks[0]["page"] != r["source_pages"][0]
            ):
                reject(hits[w], "missing_start_block")
                continue
            b = blocks[0]
            requests[b["page"]].append((w, ordinal, r["id"], b["block"]))
    seen = set()
    # PDF traversal also authenticates the previous first eligible bold Ayto spans.
    with fitz.open(pdf("ayto")) as doc:
        for n, pg in enumerate(doc, 1):
            blocks = pg.get_text("dict")["blocks"]
            for b in blocks:
                for ln in b.get("lines", []):
                    for s in ln["spans"]:
                        w = s["text"].strip()
                        if (
                            w not in old_frames
                            or w in seen
                            or s["font"] != "Helvetica-Bold"
                        ):
                            continue
                        frame = normalize_strip(ayto_crop(pg, s["bbox"]))
                        if frame.any():
                            data.check(
                                ink_key(frame) == old_frames[w],
                                "Historical Ayto crop drift",
                            )
                            seen.add(w)
                            pages["ayto_test"].add(("ayto", n))
            by_index = {b["number"]: b for b in blocks}
            for w, ordinal, entry, block in requests.get(n, []):
                spans = [
                    (i, j, s)
                    for i, ln in enumerate(by_index.get(block, {}).get("lines", []))
                    for j, s in enumerate(ln["spans"])
                    if s["text"].strip()
                ]
                resolved = heading(spans, w)
                if resolved is None:
                    reject(hits[w], "unverified_start_span")
                    continue
                i, j, s, index = resolved
                crop = ayto_crop(pg, s["bbox"])
                frame = normalize_strip(crop)
                if not frame.any():
                    reject(hits[w], "no_normalized_ink")
                    continue
                loc = dict(
                    entry=entry,
                    ordinal=ordinal,
                    page=n,
                    block=block,
                    line=i,
                    span=j,
                    box=list(s["bbox"]),
                    font=s["font"],
                    white_index=index,
                )
                accept(hits[w], loc, crop, ink_key(frame), payload)
    data.check(seen == set(old_frames), "Incomplete historical Ayto replay")
    for item in hits.values():
        data.check(
            item["valid"] == sorted(item["valid"], key=lambda x: x["ordinal"]),
            "Ayto publisher traversal disagrees with entry order",
        )
    return hits


def book_record(book, item, frames, pages):
    selected = item["selected"]
    status = "available" if selected else "unresolved" if item["matches"] else "absent"
    out = dict(
        status=status,
        png=None,
        page=None,
        entry=None,
        locator=None,
        matched_entries=item["matches"],
        eligible_addresses=len(item["valid"]),
        duplicates=max(0, len(item["valid"]) - 1),
        rejected=dict(item["rejects"]),
        other_addresses=item["valid"][1:],
    )
    data.check(
        item["matches"] == len(item["valid"]) + sum(item["rejects"].values()),
        "An entry escaped accounting",
    )
    if selected:
        out.update(
            png=selected["png"],
            page=selected["page"],
            entry=selected["entry"],
            locator=selected,
        )
        out["image_exposure"] = {
            k: selected["normalized_sha256"] in v for k, v in frames.items()
        }
        out["page_exposure"] = {
            k: (book, selected["page"]) in v for k, v in pages.items()
        }
    return out


def summary(rows, book):
    chosen = []
    exposure = Counter()
    distinct = defaultdict(set)
    for r in rows:
        options = [r["books"][b] for b in (BOOKS if book == "any" else [book])]
        options = [a for a in options if a["png"]]
        if not options:
            continue
        chosen.append(r)
        distinct["png"].add(options[0]["png"])
        category = (
            "both"
            if r["exposure"]["real_train"] and r["exposure"]["synthetic_train"]
            else "real"
            if r["exposure"]["real_train"]
            else "synthetic"
            if r["exposure"]["synthetic_train"]
            else "neither"
        )
        exposure[category] += 1
        distinct[category + "_heads"].add(r["head"])
        distinct[category + "_groups"].add(r["group"])
    return dict(
        requests=len(chosen),
        heads=len({r["head"] for r in chosen}),
        groups=len({r["group"] for r in chosen}),
        unique_first_png=len(distinct["png"]),
        training_spelling_requests=dict(exposure),
        training_spelling_heads={
            k: len(distinct[k + "_heads"])
            for k in ("real", "synthetic", "both", "neither")
        },
        training_spelling_groups={
            k: len(distinct[k + "_groups"])
            for k in ("real", "synthetic", "both", "neither")
        },
    )


def replay(book, r, archive):
    address = r["books"][book]["locator"]
    with fitz.open(pdf(book)) as doc:
        pg = doc[address["page"] - 1]
        if book == "ayto":
            orig = ayto_crop(pg, address["box"])
        else:
            x, y, x2, y2 = address["pixel_box"]
            orig = gray(pg, 1600)[y:y2, x:x2]
    raw = archive.read(address["png"] + ".png")
    with Image.open(io.BytesIO(raw)) as im:
        data.check(
            im.mode == "L" and np.array_equal(orig, np.asarray(im)),
            "PDF pixel replay failed",
        )
    data.check(
        data.digest(raw) == address["png"] and png_bytes(orig) == raw,
        "PNG replay failed",
    )
    return dict(
        id=r["id"],
        head=r["head"],
        book=book,
        split=r["split"],
        entry=address["entry"],
        page=address["page"],
        png=address["png"],
        grayscale_sha256=ink_key(orig),
        width=orig.shape[1],
        height=orig.shape[0],
    )


def main():
    cv2.setNumThreads(1)
    shelf = json.loads(SHELF.read_bytes())
    for b in BOOKS:
        data.check(
            data.sha(pdf(b)) == shelf[b]["sha256"]
            and data.sha(entries(b)) == shelf[b]["text_ingest"]["source_sha256"],
            "Original source changed for " + b,
        )
    rows = {
        s: [
            dict(id=r["id"], group=r["group"], head=r["head"], split=s, ordinal=i)
            for i, r in enumerate(data.inputs(s))
        ]
        for s in data.SPLITS
    }
    data.check(
        [len(rows[s]) for s in data.SPLITS] == [699, 811], "Source cohort changed"
    )
    wanted = {r["head"] for split in rows.values() for r in split}
    sets, frames, stats, prior, old_pages, ayto_frames = roster()
    pages = dict(
        real_train=set(), jin_fresh=set(), jin_parts=old_pages, ayto_test=set()
    )
    payload = {}
    by_book = {b: collect_jin(b, wanted, prior[b], payload, pages) for b in BOOKS[:2]}
    by_book["ayto"] = collect_ayto(wanted, ayto_frames, payload, pages)
    PUB.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    frozen = PUB / "preparation.json"
    data.check(not frozen.exists(), "Preparation already sealed")
    for split, cases in rows.items():
        for r in cases:
            w = r["head"]
            r["books"] = {
                b: book_record(b, by_book[b][w], frames, pages) for b in BOOKS
            }
            r["exposure"] = {k: w in v for k, v in sets.items()}
        raw = b"".join(compact(r) + b"\n" for r in cases)
        (PUB / (split + ".sources.jsonl.gz")).write_bytes(gzip.compress(raw, mtime=0))
    tmp = WORK / "pixels.tmp"
    with zipfile.ZipFile(tmp, "w") as z:
        for key, raw in sorted(payload.items()):
            fixed_write(z, key + ".png", raw)
    tmp.replace(WORK / "pixels.zip")
    fixed = []
    with zipfile.ZipFile(WORK / "pixels.zip") as z:
        for cases in rows.values():
            for b in BOOKS:
                seen = set()
                for r in cases:
                    if r["head"] in seen or not r["books"][b]["png"]:
                        continue
                    fixed.append(replay(b, r, z))
                    seen.add(r["head"])
                    if len(seen) == 3:
                        break
        for name in z.namelist():
            data.check(data.digest(z.read(name)) + ".png" == name, "Invalid member")
    write_json(
        PUB / "replay.json", dict(cases=fixed, all_zip_members_verified=len(payload))
    )
    counts = {
        s: {b: summary(cases, b) for b in (*BOOKS, "any")} for s, cases in rows.items()
    }
    addresses = {}
    for b, hits in by_book.items():
        rejects = Counter()
        for h in hits.values():
            rejects.update(h["rejects"])
        addresses[b] = dict(
            index_matches=sum(h["matches"] for h in hits.values()),
            rejected=dict(rejects),
            valid_addresses=sum(len(h["valid"]) for h in hits.values()),
            duplicate_addresses=sum(max(0, len(h["valid"]) - 1) for h in hits.values()),
            unsupported_matched_heads=sum(
                1 for h in hits.values() if h["matches"] and not h["valid"]
            ),
        )
    bound = [
        PROTOCOL,
        PROTOCOL.with_name("printed_derivative_heads_locator.md"),
        SHELF,
        SCAN,
        Path(__file__).resolve(),
        data.RECEIPT,
        data.ROOT / "scripts/train_scan_word_reader.py",
        data.ROOT / "scripts/etym/prepare_scan_words.py",
        data.ROOT / "scripts/etym/prepare_reference_shelf.py",
        data.ROOT / "ilm/visual_lm/word_strip.py",
        data.ROOT / "scripts/etym/dictionary_parts.py",
        *(data.PUBLIC / (s + ".sources.jsonl.gz") for s in data.SPLITS),
    ]
    result = dict(
        files={
            p.name: data.sha(p)
            for p in [
                PUB / "replay.json",
                *(PUB / (s + ".sources.jsonl.gz") for s in data.SPLITS),
            ]
        },
        private_pixels_sha256=data.sha(WORK / "pixels.zip"),
        png_members=len(payload),
        bindings={str(p.relative_to(data.ROOT)): data.sha(p) for p in bound},
        editions={
            b: dict(
                pdf_sha256=shelf[b]["sha256"],
                entries_sha256=shelf[b]["text_ingest"]["source_sha256"],
            )
            for b in BOOKS
        },
        exposure=stats,
        historical_jin_records_replayed={b: len(v) for b, v in prior.items()},
        historical_ayto_first_spans_replayed=len(ayto_frames),
        address_counts_distinct_heads=addresses,
        coverage=counts,
        scope="Indexed entries and named supervised/evaluated print rosters only. Other optical exposure is unresolved. Pages may recur across records. Source-side first-line geometry can retain stars or imperfect segmentation.",
    )
    write_json(frozen, result)
    print(json.dumps(counts), flush=True)
    print(data.sha(frozen), flush=True)


if __name__ == "__main__":
    main()
