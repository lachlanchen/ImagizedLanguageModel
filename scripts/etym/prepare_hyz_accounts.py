"""Compare full pictured groups with numbered accounts without model predictions."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from fractions import Fraction
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryFile
import unicodedata
from zipfile import ZipFile, ZipInfo

import fitz
import pyarrow.parquet as pq
from PIL import Image

from scripts.etym import hyz_accounts as api, qualify_oracle_meanings as old

ROOT, PUBLIC, PRIVATE = old.ROOT, api.PUBLIC, api.PRIVATE
H, require = api.digest, api.require
ROSTERS = ROOT / "references/evidence/obimd_gap_data"
CORPUS = ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz"
BITS = ROOT / "datasets/ilm_etym/glyphs/obimd_oracle.parquet"
PROTOCOL = ROOT / "references/hyz_account_alignment_protocol.md"
HEAD = re.compile(r"^(\d{1,3})\.(\d+)(?![\d.+-])")
FUNCTION = set(
    """a an the to of for in on at by with from and or is are was be will would
should shall has have had we i it he his our they that this divined divination tested
jia yi bing ding wu ji geng xin ren gui zi chou yin mao chen si wei shen you xu hai""".split()
)
STEMS = "jia yi bing ding wu ji geng xin ren gui".split()
BRANCHES = "zi chou yin mao chen si wu wei shen you xu hai".split()
FUNCTION.update(s + b for s in STEMS for b in BRANCHES)
OFFSETS = {"rubbing": 475963419, "facsimile": 185129486}


def rows(path):
    with gzip.open(path, "rb") as f:
        return list(map(json.loads, f))


def dump(path, records):
    raw = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for r in records
    )
    path.write_bytes(gzip.compress(raw, mtime=0))


def graph(c):
    return len(c) == 1 and old.ink_text(c)


def tokens(raw):
    """Single editorial readings are local to the immediately preceding position."""
    raw = unicodedata.normalize("NFC", re.sub(r"\s+", "", raw)).translate(
        str.maketrans("（）［］", "()[]")
    )
    positions = []
    well_formed = True
    i = 0
    while i < len(raw):
        c = raw[i]
        if c in "([<":
            close = {"(": ")", "[": "]", "<": ">"}[c]
            end = raw.find(close, i + 1)
            if end < 0:
                well_formed = False
                i += 1
                continue
            text = raw[i + 1 : end]
            if (
                c == "("
                and len(text) == 1
                and graph(text)
                and positions
                and positions[-1]
            ):
                positions[-1] = tuple(dict.fromkeys((*positions[-1], text)))
            elif c == "[":
                positions.extend(() for _ in range(max(1, sum(graph(x) for x in text))))
            else:
                well_formed = False
                positions.append(())
            i = end + 1
        elif graph(c):
            positions.append((c,))
            i += 1
        elif c in "□▢■�…◇":
            positions.append(())
            i += 1
        elif c in "*＊" and positions:
            positions[-1] = ()
            i += 1
        else:
            # Preserve an unreadable mark for competition, exclude from enrollment.
            well_formed = False
            positions.append(())
            i += 1
    return positions, well_formed


def bbox(box):
    return [round(float(x), 2) for x in box]


def extract_page(page):
    # Use a text-only block index for reproducible readback; collect images separately.
    blocks = page.get_text(
        "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    )["blocks"]
    lines = []
    for b, block in enumerate(blocks):
        for j, line in enumerate(block.get("lines", [])):
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if not text or line["bbox"][1] < 45:
                continue
            lines.append(
                dict(box=line["bbox"], spans=spans, text=text, block=b, line=j)
            )
    return sorted(
        lines, key=lambda line: (line["box"][1], line["box"][0])
    ), page.get_image_info()


def ref_line(line, page):
    return dict(
        page=page,
        block=line["block"],
        line=line["line"],
        bbox=bbox(line["box"]),
        line_sha256=H(line["text"].encode()),
    )


def events(lines):
    result = []
    for line in lines:
        s = next(s for s in line["spans"] if s["text"].strip())
        if (
            s["font"] == "DGMetaScience-Bold"
            and s["size"] > 13
            and re.match(r"^HYZ\s*\d", line["text"])
        ):
            result.append(("heading", line))
        elif (
            HEAD.match(line["text"]) and 9 <= s["size"] < 10 and 49 < s["bbox"][0] < 62
        ):
            result.append(("account", line))
    return result


def body(page, lines, imgs, anchor, bottom, following):
    top = anchor["box"][1]
    area = [
        line
        for line in lines
        if top - 3 <= line["box"][1] < bottom - 3
        and max(s["size"] for s in line["spans"]) >= 8.6
    ]
    x = anchor["box"][0]
    english = [
        line
        for line in area
        if line["box"][1] > top + 6
        and abs(line["box"][0] - x - 21) < 7
        and re.search("[a-zA-Z]", line["text"])
    ]
    first_y = english[0]["box"][1] if english else bottom
    chinese = [line for line in area if line["box"][1] < first_y - 3]
    # Collect separate PDF line fragments on the same printed baseline and interleave images.
    units = []
    for line in chinese:
        for s in line["spans"]:
            if s["size"] < 8.6 or not s["text"].strip():
                continue
            units.append((s["bbox"], s["text"]))
    for im in imgs:
        box = im["bbox"]
        if (
            top - 6 <= (box[1] + box[3]) / 2 < first_y
            and 3 < box[2] - box[0] < 35
            and box[3] - box[1] < 25
        ):
            units.append((box, "□"))
    units.sort(key=lambda item: (item[0][1] + item[0][3]) / 2)
    bands = []
    for box, t in units:
        mid = (box[1] + box[3]) / 2
        if not bands or mid - bands[-1][0] > 6:
            bands.append((mid, []))
        bands[-1][1].append((box[0], t))
    chinese_text = "".join(
        t for _, band in bands for _, t in sorted(band, key=lambda a: a[0])
    ).strip()
    marker = HEAD.match(chinese_text)
    ts, ok = tokens(chinese_text[marker.end() :] if marker else chinese_text)
    english_lines = []
    if english:
        for line in area:
            if line["box"][1] < first_y - 0.1:
                continue
            # An unindented or detached block cannot be silently joined to an answer.
            if abs(line["box"][0] - x - 21) >= 7 or (
                english_lines and line["box"][1] - english_lines[-1]["box"][1] > 19
            ):
                ok = False
                break
            english_lines.append(line)
    ordinary = " ".join(
        "".join(s["text"] for s in line["spans"] if s["size"] >= 8.6).strip()
        for line in english_lines
    )
    words = re.findall(r"[A-Za-z]+", ordinary.lower())
    complete = (
        bool(re.search(r"""[.?!][’'"”\)\]]*\s*$""", ordinary))
        and "…" not in ordinary
        and "..." not in ordinary
    )
    if following and english_lines:
        # A body line on the next page before its first heading/number can continue this account.
        complete = False
    return dict(
        tokens=ts,
        parse_ok=ok and bool(marker),
        english=[ref_line(line, page) for line in english_lines],
        chinese=[ref_line(line, page) for line in chinese],
        words=len(words),
        substantive=complete and len(words) >= 4 and len(set(words) - FUNCTION) >= 2,
        complete=complete,
    )


def book_accounts():
    doc = api._edition()
    pages = [extract_page(doc[p]) for p in range(85, 407)]
    heading = ""
    result = defaultdict(list)
    for k, (lines, images) in enumerate(pages):
        ev = events(lines)
        for i, (kind, line) in enumerate(ev):
            if kind == "heading":
                heading = line["text"]
                continue
            n, sub = map(int, HEAD.match(line["text"]).groups())
            next_event = ev[i + 1][1]["box"][1] if i + 1 < len(ev) else 10000
            continuation = False
            if i + 1 == len(ev) and k + 1 < len(pages):
                nx = pages[k + 1][0]
                boundary = min((y["box"][1] for _, y in events(nx)), default=10000)
                continuation = any(
                    q["box"][1] < boundary - 3
                    and any(8.6 <= s["size"] <= 10 for s in q["spans"])
                    and re.search("[A-Za-z]", q["text"])
                    for q in nx
                )
            result[n].append(
                dict(
                    number=sub,
                    page=k + 86,
                    bbox=bbox(line["box"]),
                    direct=bool(re.fullmatch(rf"HYZ\s+{n}", heading)),
                    **body(k + 86, lines, images, line, next_event, continuation),
                )
            )
    return result


def align(a, b):
    """Optimal string alignment with adjacent swaps. Keep the chosen whole path."""
    n, m = len(a), len(b)
    # Maximize zero-cost evidence among paths attaining the same minimum distance.
    dp = {(0, 0): (0, 0)}
    prev = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if not (i or j):
                continue
            cand = []
            if i and j:
                same = a[i - 1] in b[j - 1]
                cand.append(
                    (
                        i - 1,
                        j - 1,
                        int(not same),
                        int(same),
                        "match" if same else "different",
                    )
                )
            if (
                i >= 2
                and j >= 2
                and a[i - 2] != a[i - 1]
                and a[i - 2] in b[j - 1]
                and a[i - 1] in b[j - 2]
            ):
                cand.append((i - 2, j - 2, 1, 2, "swap"))
            if i:
                cand.append((i - 1, j, 1, 0, "source_only"))
            if j:
                cand.append((i, j - 1, 1, 0, "edition_only"))
            value, step = min(
                (
                    ((dp[u, v][0] + cost, dp[u, v][1] - matches), (u, v, op))
                    for u, v, cost, matches, op in cand
                ),
                key=lambda x: x[0],
            )
            dp[i, j] = value
            prev[i, j] = step
    i, j = n, m
    path = []
    while i or j:
        u, v, op = prev[i, j]
        path.append([op, u, i, v, j])
        i, j = u, v
    path.reverse()
    score = 1 - Fraction(dp[n, m][0], max(n, m, 1))
    return score, path


def group_rows():
    old.sources()
    prim = json.loads((old.PRIVATE / "data.json").read_bytes())
    require(
        H(CORPUS.read_bytes())
        == "082404fb3c51efb72dae82c23563cc84bf1d5238d19964a42e9bccdfad8e1cc8",
        "Changed corpus",
    )
    indexed = {r["piece"]: r for r in rows(CORPUS) if r["piece"].startswith("HD")}
    for i, p in enumerate(prim):
        piece = p["RubbingName"]
        if piece not in indexed:
            continue
        gs = []
        for j, g in enumerate(p["RecordUtilSentenceGroupVoList"]):
            match = re.fullmatch(r"InscriptionSentence(\d+)", g["GroupCategory"])
            if not match:
                continue
            orig = sorted(
                enumerate(g["RecordUtilOracleCharVoList"]),
                key=lambda m: m[1]["OrderNumber"],
            )
            projected = indexed[piece]["groups"][j]
            require(projected["kind"] == g["GroupCategory"], "Wrong projected group")
            chars = []
            slots = []
            for (k, s), v in zip(orig, projected["signs"], strict=True):
                require(s["Label"] == v["label"], "Wrong projected sign")
                chars.append(
                    unicodedata.normalize("NFC", v["char"])
                    if v["char"] and graph(v["char"]) and not s["SeatFont"]
                    else None
                )
                slots.append(
                    dict(
                        slot=k,
                        order=s["OrderNumber"],
                        xywh=list(map(int, s["Position"].split(","))),
                        glyph_id=v["glyph_id"],
                        placeholder=s["SeatFont"],
                    )
                )
            gs.append(dict(j=j, ordinal=int(match[1]), chars=chars, slots=slots))
        yield i, piece, p, gs


def evaluate():
    book = book_accounts()
    prior = {
        (r["id"], r["group_index"]) for r in rows(old.PUBLIC / "strict_lines.jsonl.gz")
    }
    exposures = {}
    piece_seen = {}
    for split in ("train", "dev", "test"):
        for r in rows(ROSTERS / (split + ".sources.jsonl.gz")):
            exposures[r["piece"], r["group"]] = split
            require(
                piece_seen.setdefault(r["piece"], split) == split,
                "Prior split across piece",
            )
    candidates = []
    for i, piece, p, groups in group_rows():
        n = int(piece[2:])
        aa = book[n]
        grid = [[align(g["chars"], a["tokens"]) for a in aa] for g in groups]
        ordinal_count = Counter(a["number"] for a in aa)
        for k, g in enumerate(groups):
            j = g["j"]
            num = g["ordinal"]
            account = f"{n}.{num}"
            order = sorted(range(len(aa)), key=lambda t: -grid[k][t][0])
            row = dict(
                id="HYZ/" + account,
                piece=piece,
                piece_index=i,
                reader_id=f"{piece}/{j}",
                group_index=j,
                group_category="InscriptionSentence" + str(num),
                account=account,
                prior_strict=(piece, j) in prior,
                old_split=piece_seen.get(piece),
                old_group_split=exposures.get((piece, j)),
                positions=len(g["chars"]),
                carrier_accounts=len(aa),
                carrier_groups=len(groups),
            )
            addressed = [t for t in order if aa[t]["number"] == num]
            if not addressed:
                row["reason"] = "no_numbered_account"
                candidates.append((row, None))
                continue
            t = addressed[0]
            a = aa[t]
            score, path = grid[k][t]
            fwd = next((v for v in order if v != t), None)
            rev = max(
                (idx for idx in range(len(groups)) if idx != k),
                key=lambda idx: grid[idx][t][0],
                default=None,
            )
            matched = [
                g["chars"][pos]
                for op, lo, hi, _, _ in path
                if op in ("swap", "match")
                for pos in range(lo, hi)
            ]
            row.update(
                score=float(score),
                runner_account=None if fwd is None else f"{n}.{aa[fwd]['number']}",
                runner_score=None if fwd is None else float(grid[k][fwd][0]),
                runner_group=None if rev is None else groups[rev]["j"],
                runner_group_score=None if rev is None else float(grid[rev][t][0]),
                matched=len(matched),
                distinct=len(set(matched)),
                pdf_page=a["page"],
                bbox=a["bbox"],
                alignment=path,
            )
            orders = [s["order"] for s in g["slots"]]
            reasons = [
                name
                for bad, name in (
                    (row["prior_strict"], "prior_strict"),
                    (not a["direct"], "compound_heading"),
                    (ordinal_count[num] != 1, "duplicate_account"),
                    (score < Fraction(3, 4), "score"),
                    (
                        fwd is not None and score - grid[k][fwd][0] < Fraction(12, 100),
                        "account_margin",
                    ),
                    (
                        rev is not None and score - grid[rev][t][0] < Fraction(12, 100),
                        "group_margin",
                    ),
                    (len(matched) < 5 or len(set(matched)) < 3, "anchors"),
                    (not a["parse_ok"], "uncertain_layout"),
                    (not a["substantive"], "fragment_or_short"),
                    (len(set(orders)) != len(orders), "tied_order"),
                    (
                        any(s["placeholder"] or not s["glyph_id"] for s in g["slots"]),
                        "unpictured_position",
                    ),
                )
                if bad
            ]
            row["flags"] = reasons
            row["reason"] = reasons[0] if reasons else "candidate"
            candidates.append(
                (
                    row,
                    dict(g=g, a=a, archive={kind: p[kind.title()] for kind in OFFSETS}),
                )
            )
    return candidates


@contextmanager
def photo_archive(kind):
    import requests

    size, oid = old.ARCHIVES[kind]
    start = OFFSETS[kind]
    path = PRIVATE / (kind + ".hd-range")
    full = (
        ROOT / "artifacts/oracle_rubbing_source/rubbing.zip"
        if kind == "rubbing"
        else None
    )
    if not path.exists() and full and full.is_file():
        with full.open("rb") as original:
            original.seek(start)
            path.write_bytes(original.read())
    if not path.exists():
        remote = old.HF + kind + ".zip"
        response = requests.get(
            remote,
            headers={"Range": f"bytes={start}-{size-1}"},
            params={"hd_slice": start},
            timeout=(15, 90),
        )
        response.raise_for_status()
        require(
            response.status_code == 206
            and response.headers.get("Content-Range")
            == f"bytes {start}-{size-1}/{size}",
            "Wrong ZIP interval",
        )
        require(len(response.content) == size - start, "Incomplete ZIP interval")
        path.write_bytes(response.content)
    tail = path.read_bytes()
    prev = json.loads((old.PUBLIC / "qualification.json").read_bytes())
    require(
        len(tail) == size - start
        and H(tail[-2 * 1024**2 :]) == prev["images"][kind]["directory_tail_sha256"]
        and oid == prev["images"][kind]["archive_lfs_sha256"],
        "Wrong ZIP directory",
    )
    with TemporaryFile() as sparse:
        sparse.seek(start)
        sparse.write(tail)
        del tail
        with ZipFile(sparse) as archive:
            yield archive


def selected_pixels(row, item, photos, bit_map):
    from scripts.etym.build_glyphs import bits_of

    record = {}
    pngs = {}
    slots = item["g"]["slots"]
    for kind, (gray, sha, crc) in photos.items():
        crops = []
        images = []
        offset = 0
        for s in slots:
            x, y, w, h = s["xywh"]
            if (
                min(w, h) <= 0
                or min(x, y) < 0
                or x + w > gray.width
                or y + h > gray.height
            ):
                return None, "out_of_image"
            tile = gray.crop((x, y, x + w, y + h))
            if tile.getextrema()[0] == tile.getextrema()[1]:
                return None, "constant_crop"
            crop = {**s, "strip_x": offset, "gray_sha256": H(tile.tobytes())}
            if kind == "facsimile":
                bits = bits_of(tile)
                matches = bit_map.get((s["glyph_id"], x, y, w, h), set())
                if not bits or matches != {H(bits)}:
                    return None, "native_bit_mismatch"
                crop["native64_sha256"] = H(bits)
            crops.append(crop)
            images.append(tile)
            offset += w
        strip = Image.new("L", (offset, max(im.height for im in images)), 255)
        for crop, tile in zip(crops, images, strict=True):
            strip.paste(tile, (crop["strip_x"], 0))
        buf = BytesIO()
        strip.save(buf, "PNG")
        payload = buf.getvalue()
        digest = H(payload)
        pngs[digest] = payload
        record[kind] = dict(
            member=item["archive"][kind],
            member_sha256=sha,
            crc32=crc,
            dimensions=list(gray.size),
            png_sha256=digest,
            strip_dimensions=list(strip.size),
            crops=crops,
        )
    return (record, pngs), None


def select_review(candidates):
    ordered = sorted(
        candidates,
        key=lambda p: (
            H(("hyz-ordered-review-v1|" + p[0]["account"]).encode()),
            p[0]["account"],
        ),
    )
    success = [q for q in ordered if q[0]["reason"] == "candidate"][:8]
    close = [
        q for q in ordered if q[0]["reason"] in ("account_margin", "group_margin")
    ][:4]
    return success + close


def select_photos(candidates):
    require(
        H(BITS.read_bytes())
        == "5b292d056a005e1f99a9b908acb904e1fee7d0e59423d896fc1dc116b6ec2995",
        "Changed sign parquet",
    )
    projection = defaultdict(set)
    columns = ["glyph_id", "bits", "x", "y", "w", "h"]
    parquet = pq.ParquetFile(BITS)
    for batch in parquet.iter_batches(
        batch_size=4096, columns=columns, use_threads=False
    ):
        for r in batch.to_pylist():
            if r["glyph_id"].startswith("obimd:HD"):
                projection[(r["glyph_id"], r["x"], r["y"], r["w"], r["h"])].add(
                    H(r["bits"])
                )
    pngs = {}
    last_piece = None
    with ExitStack() as stack:
        archives = {k: stack.enter_context(photo_archive(k)) for k in OFFSETS}
        for row, item in candidates:
            if row["reason"] != "candidate":
                continue
            if row["piece"] != last_piece:
                photos = {}
                for kind, z in archives.items():
                    member = item["archive"][kind]
                    raw = z.read(member)
                    photos[kind] = (
                        Image.open(BytesIO(raw)).convert("L"),
                        H(raw),
                        f"{z.getinfo(member).CRC:08x}",
                    )
                last_piece = row["piece"]
            result, reason = selected_pixels(row, item, photos, projection)
            if reason:
                row["reason"] = reason
                continue
            record, payloads = result
            row["source"] = record
            row["english"] = item["a"]["english"]
            row["chinese_lines"] = item["a"]["chinese"]
            row["english_sha256"] = H(api.read_answer(row).encode())
            row["alternative_matches"] = sum(
                op == "match" and len(item["a"]["tokens"][v]) > 1
                for op, u, i, v, j in row["alignment"]
            )
            row["read_as_only"] = sum(
                op == "match" and item["g"]["chars"][u] != item["a"]["tokens"][v][0]
                for op, u, i, v, j in row["alignment"]
            )
            row["unread_source_positions"] = [
                i for i, c in enumerate(item["g"]["chars"]) if c is None
            ]
            row["unread_edition_positions"] = [
                i for i, v in enumerate(item["a"]["tokens"]) if not v
            ]
            pngs.update(payloads)
    return pngs


def write_review_pack(candidates):
    from PIL import ImageDraw

    desk = PRIVATE / "review"
    desk.mkdir(exist_ok=True)
    aa = book_accounts()
    with ExitStack() as stack:
        archives = {k: stack.enter_context(photo_archive(k)) for k in OFFSETS}
        for row, item in select_review(candidates):
            addr = item["a"]
            pub = "".join(c or "?" for c in item["g"]["chars"])
            seq = " ".join("/".join(sorted(x)) or "?" for x in addr["tokens"])

            def printed(a):
                return (
                    api.read_answer({"english": a["chinese"]})
                    + "\n"
                    + api.read_answer({"english": a["english"]})
                )

            runners = [
                a
                for a in aa[int(row["piece"][2:])]
                if row["runner_account"] == f"{int(row['piece'][2:])}.{a['number']}"
            ]
            (desk / (row["account"] + ".txt")).write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                k: row[k]
                                for k in (
                                    "id",
                                    "group_index",
                                    "reason",
                                    "score",
                                    "runner_score",
                                    "runner_group",
                                    "runner_group_score",
                                    "positions",
                                    "matched",
                                    "distinct",
                                )
                            }
                        ),
                        "OBIMD: " + pub,
                        "PDF positions: " + seq,
                        printed(addr),
                        "Runner " + str(row["runner_account"]),
                        *(printed(a) for a in runners),
                    ]
                )
            )
            doc = api._edition()
            box = fitz.Rect(addr["bbox"])
            for line in addr["chinese"] + addr["english"]:
                box |= fitz.Rect(line["bbox"])
            box.x0 = max(0, box.x0 - 4)
            box.x1 = doc[addr["page"] - 1].rect.width - 26
            box.y0 -= 3
            box.y1 += 2
            pix = doc[addr["page"] - 1].get_pixmap(clip=box, matrix=fitz.Matrix(2, 2))
            page_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            strips = []
            views = []
            for kind, z in archives.items():
                im = Image.open(BytesIO(z.read(item["archive"][kind]))).convert("RGB")
                mark = ImageDraw.Draw(im)
                tiles = []
                for idx, s in enumerate(item["g"]["slots"]):
                    x, y, w, h = s["xywh"]
                    if w <= 0 or h <= 0:
                        continue
                    crop = im.crop((x, y, x + w, y + h))
                    crop.thumbnail((74, 80))
                    tiles.append(crop)
                for s in item["g"]["slots"]:
                    x, y, w, h = s["xywh"]
                    mark.rectangle((x, y, x + w, y + h), outline="red", width=5)
                im.thumbnail((345, 280))
                views.append(im)
                strip = Image.new("RGB", (max(1, len(tiles)) * 76, 82), "white")
                for idx, tile in enumerate(tiles):
                    strip.paste(tile, (76 * idx, 0))
                strips.append(strip)
            board = Image.new(
                "RGB",
                (
                    max(page_img.width, 700, *[q.width for q in strips]),
                    page_img.height + 448,
                ),
                "white",
            )
            board.paste(page_img, (0, 0))
            for i, im in enumerate(strips):
                board.paste(im, (0, page_img.height + i * 82))
            for i, im in enumerate(views):
                board.paste(im, (i * 350, page_img.height + 164))
            board.save(desk / (row["account"] + ".png"))


def run(review_only=False):
    PRIVATE.mkdir(exist_ok=True)
    candidates = evaluate()
    pngs = select_photos(candidates)
    sample = select_review(candidates)
    if review_only:
        write_review_pack(candidates)
        print([(r["account"], r["reason"]) for r, _ in sample])
        print(Counter(r["reason"] for r, _ in candidates))
        return
    reviews = json.loads((PUBLIC / "manual.json").read_bytes())
    require(
        [v["account"] for v in reviews] == [r["account"] for r, _ in sample],
        "Review roster changed",
    )
    exclusions = {v["account"] for v in reviews if not v["verified"]}
    accounts = []
    decisions = []
    for row, item in candidates:
        if row["reason"] == "candidate":
            row["reason"] = (
                "manual_exclusion" if row["account"] in exclusions else "admitted"
            )
        if row["reason"] == "admitted":
            accounts.append(row)
        decisions.append(
            {
                k: v
                for k, v in row.items()
                if k not in ("source", "english", "chinese_lines")
            }
        )
    require(
        len(decisions) == 968
        and len({(r["piece"], r["group_index"]) for r in decisions}) == 968,
        "Group coverage",
    )
    require(len({r["account"] for r in accounts}) == len(accounts), "Nonunique account")
    dump(PUBLIC / "accounts.jsonl.gz", accounts)
    dump(PUBLIC / "decisions.jsonl.gz", decisions)
    with ZipFile(PUBLIC / "pixels.zip", "w") as z:
        for sha in sorted(
            {s["png_sha256"] for r in accounts for s in r["source"].values()}
        ):
            z.writestr(ZipInfo(sha + ".png"), pngs[sha])
    files = ["accounts.jsonl.gz", "decisions.jsonl.gz", "pixels.zip", "manual.json"]
    inputs = [
        PROTOCOL,
        ROOT / "scripts/etym/hyz_accounts.py",
        Path(__file__),
        CORPUS,
        BITS,
        old.PUBLIC / "qualification.json",
        old.PUBLIC / "strict_lines.jsonl.gz",
        old.PUBLIC / "pieces.jsonl.gz",
        *(ROSTERS / (s + ".sources.jsonl.gz") for s in ("train", "dev", "test")),
    ]
    receipt = dict(
        bound={str(p.relative_to(ROOT)): H(p.read_bytes()) for p in inputs},
        originals={n: sha for n, (_, sha) in old.FILES.items()},
        files={n: H((PUBLIC / n).read_bytes()) for n in files},
        hd_ranges={
            k: dict(start=off, sha256=H((PRIVATE / (k + ".hd-range")).read_bytes()))
            for k, off in OFFSETS.items()
        },
        total=len(decisions),
        all_pieces=len({r["piece"] for r in decisions}),
        decisions=Counter(r["reason"] for r in decisions),
        accounts=len(accounts),
        pieces=len({r["piece"] for r in accounts}),
        slots=sum(r["positions"] for r in accounts),
        old_piece_split=Counter(r["old_split"] or "unrepresented" for r in accounts),
        old_group_split=Counter(
            r["old_group_split"] or "unrepresented" for r in accounts
        ),
        old_strict_piece_overlap=sum(
            r["piece"] in {a["piece"] for a in decisions if a["prior_strict"]}
            for r in accounts
        ),
        with_read_as_positions=sum(r["alternative_matches"] > 0 for r in accounts),
        read_as_only_accounts=sum(bool(r["read_as_only"]) for r in accounts),
        with_swaps=sum(any(s[0] == "swap" for s in r["alignment"]) for r in accounts),
    )
    (PUBLIC / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in receipt.items()
                if k not in ("bound", "originals", "files", "hd_ranges")
            }
        )
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--review",
        action="store_true",
        help="Produce private pre-publication validation sheets",
    )
    run(p.parse_args().review)
