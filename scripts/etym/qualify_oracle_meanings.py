"""Audit catalog and printed account addresses without distributing the translated volume."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryFile
from zipfile import ZipFile

import fitz
from PIL import Image
import requests


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "artifacts/oracle_semantic_sources"
PUBLIC = ROOT / "references/evidence/oracle_semantic_sources"
HF = "https://huggingface.co/datasets/KLOBIP/OBIMD/resolve/4820d2f11a8f45f3347591fdcd5f6466706b0dce/"
BOOK = "https://archive.org/download/oapen-20.500.12657-23217/1006937.pdf"
FILES = {
    "data.json": (
        HF + "data.json",
        "b504b0d4e7a0126d494c161f5445c5ee4225659ff5e94182685fce35d261aa19",
    ),
    "hyz.full.pdf": (
        BOOK,
        "052dc3f45b68c22a8a702cb56dcf2c24c0daebe7d458d99559171524a95e1f4b",
    ),
}
ARCHIVES = {
    "rubbing": (
        558367972,
        "4d07dca94e94c2d17edd7fa25be72b5673161c0c2d03dac4d2c094e5341b7747",
    ),
    "facsimile": (
        210800641,
        "b1544e34ee1a6a34fc0a83475a227fd2141a67293f795eaa3c52760fedb50b0e",
    ),
}


def H(data):
    return sha256(data).hexdigest()


def cached(name, url, start=None, end=None):
    out = PRIVATE / name
    if not out.exists():
        headers = {"Range": f"bytes={start}-{end}"} if start is not None else {}
        r = requests.get(
            url,
            headers=headers,
            params={"range_start": start} if headers else None,
            timeout=(15, 90),
        )
        r.raise_for_status()
        if headers and (
            r.status_code != 206
            or not r.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{end}/"
            )
        ):
            raise ValueError(f"Wrong byte interval for {name}")
        out.write_bytes(r.content)
    raw = out.read_bytes()
    if start is not None and len(raw) != end - start + 1:
        raise ValueError("Incomplete range")
    return raw


def sources():
    for name, (url, pin) in FILES.items():
        if H(cached(name, url)) != pin:
            raise ValueError(f"Source hash mismatch {name}")


def inspect_archive(kind, requested, examples):
    size, oid = ARCHIVES[kind]
    url = HF + kind + ".zip"
    start = size - 2 * 1024**2
    tail = cached(kind + ".tail", url, start, size - 1)
    with TemporaryFile() as sparse:
        sparse.seek(start)
        sparse.write(tail)
        with ZipFile(sparse) as z:
            counts = Counter(z.namelist())
            available = {k for k in requested if counts[k] == 1}
            photos = {}
            for name in sorted(examples):
                info = z.getinfo(name)
                pos = info.header_offset
                length = (
                    info.compress_size
                    + 30
                    + len(info.filename.encode())
                    + len(info.extra)
                    + 1024
                )
                data = cached(
                    kind + "-" + Path(name).name + ".range",
                    url,
                    pos,
                    min(size - 1, pos + length - 1),
                )
                sparse.seek(pos)
                sparse.write(data)
                raw = z.read(name)  # checks CRC, compressed size and member name
                with Image.open(BytesIO(raw)) as image:
                    image.load()
                    photos[name] = {
                        "member_sha256": H(raw),
                        "bytes": len(raw),
                        "dimensions": list(image.size),
                        "crc32": f"{info.CRC:08x}",
                        "local_header_offset": pos,
                    }
                (PRIVATE / (kind + "-" + Path(name).name)).write_bytes(raw)
    return available, {
        "archive_lfs_sha256": oid,
        "bytes": size,
        "directory_tail_sha256": H(tail),
        "unique_catalog_members": len(available),
        "missing": sorted(requested - available),
        "examples": photos,
    }


def ink_text(text):
    return bool(text) and all(
        0x3400 <= ord(c) <= 0x9FFF or 0x20000 <= ord(c) <= 0x323AF for c in text
    )


def accounts():
    """Recover printed body labels, excluding running titles, smaller footnotes and compound headers."""
    doc = fitz.open(PRIVATE / "hyz.full.pdf")
    heading = ""
    result = []
    for pno in range(85, 407):  # 1-based PDF 86..407, printed pp.75..396
        page = doc[pno]
        lines = []
        for block in page.get_text("dict")["blocks"]:
            for ln in block.get("lines", []):
                spans = ln["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if text:
                    lines.append((ln, spans, text))
        for i, (ln, spans, text) in enumerate(lines):
            first = next((s for s in spans if s["text"].strip()), None)
            if not first:
                continue
            if (
                first["font"] == "DGMetaScience-Bold"
                and first["size"] > 13
                and re.match(r"^HYZ\s*\d", text)
            ):
                heading = text
                continue
            m = re.match(r"^(\d{1,3})\.(\d+)(?![\d.+-])", text)
            if not m or not (
                9 <= first["size"] < 10
                and 49 < first["bbox"][0] < 62
                and ln["bbox"][1] > 45
            ):
                continue
            n, sub = map(int, m.groups())
            chinese = text[m.end() :].strip()
            # Separate a visibly space-delimited final crack tally only. Require
            # literal CJK agreement; brackets, alternate readings and gaps are ineligible.
            plain = re.sub(r"\s+[一二三四五六七八九十]+$", "", chinese).strip()
            reading = plain if ink_text(plain) and len(plain) >= 4 else None
            english = None
            for line, segments, t in lines[i + 1 : i + 7]:
                if (
                    line["bbox"][1] < ln["bbox"][1] - 1
                    or line["bbox"][1] > ln["bbox"][3] + 32
                    or re.match(r"^(?:\d+\.\d+|HYZ\s)", t)
                ):
                    break
                if (
                    any(s["size"] > 10 for s in segments)
                    or max(s["size"] for s in segments) < 9
                ):
                    continue
                if re.search(r"\b[A-Za-z]{2,}\b", t) and not any(
                    ink_text(c) for c in t
                ):
                    english = {
                        "page": pno + 1,
                        "bbox": [round(x, 2) for x in line["bbox"]],
                        "line_sha256": H(t.encode()),
                    }
                    break
            result.append(
                dict(
                    catalog=n,
                    account=sub,
                    header=heading,
                    plain=reading,
                    direct_header=bool(re.fullmatch(rf"HYZ\s+{n}", heading)),
                    pdf_page=pno + 1,
                    bbox=[round(x, 2) for x in ln["bbox"]],
                    english=english,
                )
            )
    return result


def run():
    import gzip

    PRIVATE.mkdir(exist_ok=True)
    PUBLIC.mkdir(exist_ok=True)
    sources()
    raw = json.loads((PRIVATE / "data.json").read_bytes())
    corpus = ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz"
    if (
        H(corpus.read_bytes())
        != "082404fb3c51efb72dae82c23563cc84bf1d5238d19964a42e9bccdfad8e1cc8"
    ):
        raise ValueError("Changed local sign projection")
    with gzip.open(corpus, "rb") as f:
        previous = {q["piece"]: q for q in map(json.loads, f)}
    pieces = set()
    groups = Counter()
    owners = defaultdict(set)
    slots = Counter()
    pictured = Counter()
    top_keys, group_keys, sign_keys = Counter(), Counter(), Counter()
    first = {}
    hd = []
    forms = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(raw):
        pid = p["RubbingName"]
        if pid in pieces:
            raise ValueError("Ambiguous publisher address")
        pieces.add(pid)
        top_keys.update(p.keys())
        if pid.startswith("HD"):
            hd.append((i, p))
        for j, g in enumerate(p["RecordUtilSentenceGroupVoList"]):
            group_keys.update(g.keys())
            cat = re.sub(r"\d+$", "", g["GroupCategory"])
            groups[cat] += 1
            owners[cat].add(pid)
            chars = g["RecordUtilOracleCharVoList"]
            for c in chars:
                sign_keys.update(c.keys())
            slots[cat] += len(chars)
            old = previous[pid]["groups"][j]
            cs = sorted(chars, key=lambda c: c["OrderNumber"])
            if old["kind"] != g["GroupCategory"] or [
                s["label"] for s in old["signs"]
            ] != [c["Label"] for c in cs]:
                raise ValueError("Sign projection and raw group disagree")
            if all(s["glyph_id"] for s in old["signs"]):
                pictured[cat] += 1
            first.setdefault(cat, (i, j))
            if (
                pid.startswith("HD")
                and cat == "InscriptionSentence"
                and all(
                    c["SeatFont"] == 0 and s["glyph_id"] and ink_text(s["char"])
                    for c, s in zip(cs, old["signs"], strict=True)
                )
            ):
                forms[pid]["".join(s["char"] for s in old["signs"])].append(j)
    if len(pieces) != len(raw) or len(hd) != len(
        {int(p["RubbingName"][2:]) for _, p in hd}
    ):
        raise ValueError("Ambiguous catalog number")
    entries = accounts()
    per_piece = defaultdict(list)
    for a in entries:
        per_piece[a["catalog"]].append(a)
    ledger = []
    links = []
    hd_first = hd[0][0]
    samples = {cat: (i, j) for cat, (i, j) in first.items()}
    samples["translation_first_piece"] = (hd_first, 0)
    archive_info = {}
    available = {}
    for kind in ARCHIVES:
        field = kind.title()
        names = {p[field] for p in raw}
        chosen = {raw[i][field] for i, j in samples.values()}
        available[kind], archive_info[kind] = inspect_archive(kind, names, chosen)
    for i, p in hd:
        pid = p["RubbingName"]
        n = int(pid[2:])
        book = per_piece[n]
        eligible = [a for a in book if a["direct_header"] and a["english"]]
        freq = Counter(a["plain"] for a in book if a["plain"])
        for a in eligible:
            matches = forms[pid].get(a["plain"], [])
            if len(matches) != 1 or freq[a["plain"]] != 1:
                continue
            j = matches[0]
            g = p["RecordUtilSentenceGroupVoList"][j]
            if g["GroupCategory"] != "InscriptionSentence" + str(a["account"]):
                continue
            links.append(
                dict(
                    id=pid,
                    piece_index=i,
                    group_index=j,
                    group_category=g["GroupCategory"],
                    pdf_page=a["pdf_page"],
                    account=f"{n}.{a['account']}",
                    transcription_bbox=a["bbox"],
                    english_first_line=a["english"],
                    rubbing=p["Rubbing"],
                    facsimile=p["Facsimile"],
                )
            )
        matched_groups = {
            a["group_index"]: a["account"] for a in links if a["id"] == pid
        }
        ledger.append(
            dict(
                id=pid,
                piece_index=i,
                rubbing=p["Rubbing"],
                facsimile=p["Facsimile"],
                both_images_indexed=all(
                    p[k.title()] in available[k] for k in available
                ),
                inscription_groups=sum(
                    g["GroupCategory"].startswith("InscriptionSentence")
                    for g in p["RecordUtilSentenceGroupVoList"]
                ),
                enrollment=[
                    {
                        "group_index": idx,
                        "group_category": g["GroupCategory"],
                        "qualified_account": matched_groups.get(idx),
                    }
                    for idx, g in enumerate(p["RecordUtilSentenceGroupVoList"])
                    if g["GroupCategory"].startswith("InscriptionSentence")
                ],
                detected_accounts=len(book),
                direct_header_accounts_with_english=len(eligible),
                addresses=[
                    {
                        k: a[k]
                        for k in (
                            "account",
                            "pdf_page",
                            "bbox",
                            "direct_header",
                            "english",
                        )
                    }
                    for a in book
                ],
            )
        )
    if links:
        samples["first_strict_line"] = (
            links[0]["piece_index"],
            links[0]["group_index"],
        )
    for link in links:
        samples[link["account"]] = (link["piece_index"], link["group_index"])
    witnesses = {}
    for label, (i, j) in samples.items():
        p = raw[i]
        g = p["RecordUtilSentenceGroupVoList"][j]
        data = dict(
            id=p["RubbingName"],
            piece_index=i,
            group_index=j,
            group_category=g["GroupCategory"],
            members={},
        )
        for kind in ARCHIVES:
            name = p[kind.title()]
            photos = archive_info[kind]["examples"]
            if name not in photos:
                _, extra = inspect_archive(kind, {name}, {name})
                photos.update(extra["examples"])
            im = Image.open(PRIVATE / (kind + "-" + Path(name).name)).convert("L")
            crops = []
            for raw_slot, c in sorted(
                enumerate(g["RecordUtilOracleCharVoList"]),
                key=lambda item: item[1]["OrderNumber"],
            ):
                x, y, w, h = map(int, c["Position"].split(","))
                if (
                    min(w, h) <= 0
                    or min(x, y) < 0
                    or x + w > im.width
                    or y + h > im.height
                ):
                    raise ValueError("Invalid crop")
                crop = im.crop((x, y, x + w, y + h))
                crops.append(
                    dict(
                        original_slot=raw_slot,
                        order=c["OrderNumber"],
                        xywh=[x, y, w, h],
                        gray_sha256=H(crop.tobytes()),
                        gray_extrema=crop.getextrema(),
                    )
                )
            data["members"][kind] = {
                "member": name,
                "member_sha256": photos[name]["member_sha256"],
                "crops": crops,
            }
        witnesses[label] = data
    for link in links:
        link["source_images"] = witnesses.pop(link["account"])["members"]
        # Each of the twelve admitted English renderings occupies one printed line.
        # The PDF readback below checks coordinates and text against the frozen hash.
        english = read_answer(link)
        if not english:
            raise ValueError("Empty English rendering")
    if links:
        display = witnesses["first_strict_line"]["members"]
        for kind, image in display.items():
            basename = Path(image["member"]).name
            (PUBLIC / (kind + "-" + basename)).write_bytes(
                (PRIVATE / (kind + "-" + basename)).read_bytes()
            )
    counts = dict(
        source_records=len(raw),
        schema=dict(piece=top_keys, group=group_keys, sign=sign_keys),
        groups=groups,
        pieces_per_group_type={k: len(v) for k, v in owners.items()},
        slots=slots,
        whole_group_all_glyph_ids=pictured,
        huadong_pieces=len(hd),
        heji_pieces=len(raw) - len(hd),
        book_detected_decimal_accounts=len(entries),
        joined_piece_ids_with_numbered_accounts=sum(
            bool(r["detected_accounts"]) for r in ledger
        ),
        joined_pieces_with_direct_header_and_english=sum(
            bool(r["direct_header_accounts_with_english"]) for r in ledger
        ),
        joined_detected_decimal_accounts=sum(r["detected_accounts"] for r in ledger),
        huadong_inscription_groups=sum(r["inscription_groups"] for r in ledger),
        joined_direct_header_accounts_with_english=sum(
            r["direct_header_accounts_with_english"] for r in ledger
        ),
        conservative_line_joins=len(links),
        conservative_line_pieces=len({r["id"] for r in links}),
    )
    for name, records in [("pieces", ledger), ("strict_lines", links)]:
        (PUBLIC / (name + ".jsonl.gz")).write_bytes(
            gzip.compress(
                b"".join(
                    (
                        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                    ).encode()
                    for r in records
                ),
                mtime=0,
            )
        )
    result = dict(
        files={k: {"url": v[0], "sha256": v[1]} for k, v in FILES.items()},
        counts=counts,
        images=archive_info,
        witnesses=witnesses,
        rosters={
            n: H((PUBLIC / n).read_bytes())
            for n in ["pieces.jsonl.gz", "strict_lines.jsonl.gz"]
        },
        protocol_sha256=H(
            (
                ROOT / "references/oracle_inscription_semantic_sources_protocol.md"
            ).read_bytes()
        ),
    )
    (PUBLIC / "qualification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(counts, ensure_ascii=False))


def read_answer(link):
    """Local edition lookup for one qualified printed account with its crack tally."""
    path = PRIVATE / "hyz.full.pdf"
    if H(path.read_bytes()) != FILES[path.name][1]:
        raise ValueError("Different translation edition")
    address = link["english_first_line"]
    with fitz.open(path) as doc:
        page = doc[address["page"] - 1]
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                if [round(v, 2) for v in line["bbox"]] == address["bbox"]:
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if H(text.encode()) == address["line_sha256"]:
                        return text
    raise ValueError("Translation address or text differs")


if __name__ == "__main__":
    run()
