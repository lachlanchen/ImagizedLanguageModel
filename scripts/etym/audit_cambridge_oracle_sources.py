"""Catalogue concordances and photographed inscriptions, using only source metadata."""

from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup
import fitz
from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "artifacts/historical_translation_audit"
OUT = ROOT / "references/evidence/historical_translation_audit"
THESIS = "https://api.repository.cam.ac.uk/server/api/core/bitstreams/77521265-c18e-462b-b53b-f4e1932be3f3/content"
GUIDE = "https://asia-archive.si.edu/wp-content/uploads/2020/05/Art-and-Archaeology-of-Ancient-China.pdf"
IU = "https://scholarworks.iu.edu/iuswrrest/api/core/bitstreams/878d1381-140f-4697-8888-960705250eb8/content"
MUSEUM = "https://collections.maa.cam.ac.uk/objects/457903/"
BOOKS = {
    "qin.pdf": (
        THESIS,
        "90e51386feafe263e8c8efa9ede88926bf09f62aef9f2d8e4e9dbb8e1212af09",
    ),
    "freer.pdf": (
        GUIDE,
        "5aa5a17dbca8bc378320c3d27a31cc9643dcdb45c274b7211e25638b232dcaf7",
    ),
    "primer.pdf": (
        IU,
        "f7c09b190eccc6c1dd7bc28d0a22b19d519f1eced69bdba0116cdf5e18f2f175",
    ),
}
FORGED = {197, 208, 249, 275, 300, 314, 323, 326, 504, *range(611, 699)}
MISSING = {318, 607, 608, 609}
MULTIPLE = {260, 305}
JOINED = {
    21,
    153,
    33,
    133,
    39,
    40,
    52,
    138,
    93,
    107,
    145,
    442,
    191,
    192,
    395,
    413,
    598,
    599,
}
EXCLUDED = FORGED | MISSING | MULTIPLE | JOINED
HEADER = re.compile(r"(?m)^[ \t]*Accession No\.\s+CUL\s*(\d+)\b")
UNIT = re.compile(r"(?m)^[ \t]*(\d+)\s*[.．][ \t]*(?=[^\x00-\x7f])")
OLDER = ROOT / "references/evidence/obimd_gap_data"
BOOK_ADDRESS = "https://doi.org/10.17863/CAM.135732"


def H(raw):
    return sha256(raw).hexdigest()


def fetch(name, url, *, pin=None):
    path = P / name
    if not path.exists():
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        path.write_bytes(r.content)
    raw = path.read_bytes()
    if pin is not None and H(raw) != pin:
        raise ValueError("Different source edition " + name)
    return raw


def getrows(path):
    with gzip.open(path) as f:
        return list(map(json.loads, f))


def catalogue():
    whole = subprocess.check_output(
        ["pdftotext", "-layout", str(P / "qin.pdf"), "-"]
    ).decode()
    pages = [m.start() for m in re.finditer("\f", whole)]
    start = whole.index("CUL1 (Yingcang885)\n\f180")
    end = whole.index("CHAPTER FIVE", start)
    marks = list(HEADER.finditer(whole, start, end))
    rows = []
    for index, m in enumerate(marks):
        cul = int(m[1])
        span = whole[
            m.end() : marks[index + 1].start() if index + 1 < len(marks) else end
        ]
        span = re.split(r"(?m)^[ \t]*CUL\d+\s*\(", span)[0]
        meta, sep, text = span.partition("Transcription & Translation")
        ids = re.search(
            r"(?ms)^[ \t]*Catalogue No\.[ \t]*(.*?)\n\s*(?:Purchase Date|Joint\b|Dimensions|Periodization|Weight)",
            meta,
        )
        if ids is None:
            raise ValueError("Missing concordance for " + str(cul))
        field = ids[1]
        all_heji = list(map(int, re.findall(r"(?i)\bHeji\s*(\d+)", field)))
        literal = [
            int(t.strip()[4:])
            for t in re.split(r"[,/]", field)
            if re.fullmatch(r"Heji\d+", t.strip())
        ]
        ms = list(UNIT.finditer(text))
        accounts = []
        for ix, u in enumerate(ms):
            piece = text[
                u.end() : ms[ix + 1].start() if ix + 1 < len(ms) else len(text)
            ]
            cleaned = [
                s.strip()
                for s in piece.splitlines()
                if s.strip() and "CHAPTER" not in s and not s.strip().isdigit()
            ]
            english = []
            for s in cleaned[1:]:
                if re.match(r"^(Back|Front|Remarks|Notes|Commentary)\s*:", s):
                    break
                if (
                    re.match(r"^[A-Z(…⋯]", s)
                    and re.search(r"\b[A-Za-z]{2,}\b", s)
                    and not english
                ):
                    english.append(s)
                elif english:
                    if not re.search(r"[a-zA-Z]", s) or re.search(
                        r"[\u3400-\u9fff]", s
                    ):
                        break
                    english.append(s)
            if english:
                loc = m.end() + len(meta) + len(sep) + u.start()
                accounts.append(
                    dict(
                        unit=u[1],
                        source_order=ix,
                        pdf_page=bisect_right(pages, loc) + 1,
                        answer_digest=H(" ".join(english).encode()),
                        editorial_gap=bool(re.search(r"[〼□⋯…?]|\.\.\.", piece)),
                        editorial_square_bracket="[" in piece,
                    )
                )
        rows.append(
            dict(
                cul=cul,
                pdf_page=bisect_right(pages, m.start()) + 1,
                printed_heji=all_heji,
                literal=literal,
                reported_joint="Joint" in meta,
                excluded_catalog_issue=cul in EXCLUDED,
                unit_markers=len(ms),
                english_blocks=accounts,
            )
        )
    if len(set(r["cul"] for r in rows)) != len(rows):
        raise ValueError("Duplicate accession")
    return rows


def manifest(row):
    n = row["cul"]
    url = f"https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-{n:05d}"
    raw = fetch(f"cul{n}.json", url)
    m = json.loads(raw)
    if f"CUL{n}" not in str(m["metadata"]):
        raise ValueError("Wrong accession")
    notes = [x["value"] for x in m["metadata"] if x["label"] == "Note(s)"]
    subjects = set()
    for note in notes:
        soup = BeautifulSoup(note, "html.parser")
        for a in soup.select("a[href]"):
            if "Subject%" in a["href"] or "Subject:" in a["href"]:
                subjects.add(a.get_text(" ", strip=True))
    canvases = m["sequences"][0]["canvases"]
    return dict(
        url=url,
        sha256=H(raw),
        themes=sorted(subjects),
        canvases=[c["images"][0]["resource"]["service"]["@id"] for c in canvases],
    )


def main():
    P.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (url, pin) in BOOKS.items():
        fetch(name, url, pin=pin)
    old = getrows(ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz")
    pool = {r["piece"] for r in old}
    roster = {
        s: {r["piece"] for r in getrows(OLDER / f"{s}.sources.jsonl.gz")}
        for s in ("train", "dev", "test")
    }
    hyz = ROOT / "references/evidence/oracle_semantic_sources"
    matched = getrows(hyz / "strict_lines.jsonl.gz")
    pieces = getrows(hyz / "pieces.jsonl.gz")
    hyz_overlap = {}
    for label, rows in [("all_hd", pieces), ("strict", matched)]:
        sets = {k: v for k, v in roster.items()}
        sets["outside_all"] = pool - set.union(*sets.values())
        hyz_overlap[label] = {
            k: dict(
                rows=sum(r["id"] in v for r in rows),
                pieces=len(v & {r["id"] for r in rows}),
            )
            for k, v in sets.items()
        }
    rows = catalogue()
    heji_freq = Counter(h for r in rows for h in r["printed_heji"])
    calibrated = []
    for r in rows:
        if (
            len(r["literal"]) == len(r["printed_heji"]) == 1
            and not r["reported_joint"]
            and not r["excluded_catalog_issue"]
            and heji_freq[r["literal"][0]] == 1
            and "H" + str(r["literal"][0]) not in pool
        ):
            r["iiif"] = manifest(r)
            calibrated.append(r)
    counts = Counter(t for r in calibrated for t in r["iiif"]["themes"])
    n_english = [r for r in calibrated if r["english_blocks"]]
    inspected = {}
    # Read every entry with exactly one detected numbered unit and one English block.
    # Check its translation page manually; markers can also occur across a page break.
    page_checks = {
        13: (237, "readable"),
        22: (255, "fragment"),
        60: (326, "readable"),
        61: (329, "fragment"),
        74: (357, "readable"),
        81: (374, "fragment"),
        152: (513, "fragment"),
        161: (529, "fragment"),
        563: (1014, "restored_final_graph"),
    }
    single = [
        r
        for r in calibrated
        if r["unit_markers"] == 1 and len(r["english_blocks"]) == 1
    ]
    if {r["cul"] for r in single} != set(page_checks):
        raise ValueError("Single-unit selection differs")
    line_counts = {13: 2, 22: 2, 60: 2, 61: 1, 74: 1, 81: 2, 152: 1, 161: 2, 563: 1}
    for row in single:
        n = row["cul"]
        photos = []
        for i, service in enumerate(row["iiif"]["canvases"], 1):
            url = service + "/full/1000,/0/default.jpg"
            raw = fetch(f"cul{n}-canvas{i}.jpg", url)
            im = Image.open(P / f"cul{n}-canvas{i}.jpg")
            im.load()
            photos.append(
                dict(
                    url=url,
                    encoded=H(raw),
                    pixel_rgb_sha256=H(im.convert("RGB").tobytes()),
                    size=im.size,
                )
            )
        with fitz.open(P / "qin.pdf") as doc:
            page = doc[page_checks[n][0] - 1]
            lines = [
                line
                for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
            ]
            english = lines[-line_counts[n] :]
            addresses = [
                dict(
                    bbox=list(line["bbox"]),
                    utf8_sha256=H(
                        "".join(span["text"] for span in line["spans"]).encode()
                    ),
                )
                for line in english
            ]
        inspected[n] = dict(
            english_lines=addresses,
            row=row,
            photographs=photos,
            english_pdf_page=page_checks[n][0],
            source_reading_status=page_checks[n][1],
        )
    with fitz.open(P / "freer.pdf") as doc:
        pg = doc[42]
        im = pg.get_image_info(xrefs=True)
        rub = next(i for i in im if i["xref"] == 639)
        rub_raw = doc.extract_image(rub["xref"])["image"]
        if "S1987.329" not in pg.get_text() or not any(
            "rubbing" in b[4].lower()
            for b in pg.get_text("blocks")
            if isinstance(b[4], str)
        ):
            raise ValueError("Bronze correspondence differs")
        bronze = dict(
            accession="S1987.329",
            pdf_page=43,
            printed_page=38,
            xref=639,
            dimensions=[rub["width"], rub["height"]],
            bbox=rub["bbox"],
            extracted=H(rub_raw),
        )
    maa = BeautifulSoup(fetch("maa.html", MUSEUM), "html.parser")
    cards = []
    for a in maa.select("#images a[href]"):
        url = "https://collections.maa.cam.ac.uk" + a["href"]
        name = url.rsplit("/", 1)[1]
        raw = fetch(name, url)
        with Image.open(P / name) as im:
            im.load()
            cards.append(dict(url=url, encoded=H(raw), size=im.size))
    public = dict(
        source_pdf={k: {"url": v[0], "sha256": v[1]} for k, v in BOOKS.items()},
        poppler=subprocess.run(
            ["pdftotext", "-v"], capture_output=True, text=True
        ).stderr.splitlines()[0],
        scope="Accession-labelled tables in chapter four, with explicit catalogue cross-references",
        counts=dict(
            tables=len(rows),
            any_heji=sum(bool(r["printed_heji"]) for r in rows),
            single_literal=sum(
                len(r["literal"]) == len(r["printed_heji"]) == 1 for r in rows
            ),
            physical_metadata=len(calibrated),
            with_theme=sum(bool(r["iiif"]["themes"]) for r in calibrated),
            canvases=sum(len(r["iiif"]["canvases"]) for r in calibrated),
            themes=dict(counts),
            adjacent_same_literal_theme=sum(
                a["iiif"]["themes"] == b["iiif"]["themes"]
                for a, b in zip(calibrated, calibrated[1:])
            ),
            has_english_blocks=len(n_english),
            numbered_english_blocks=sum(len(r["english_blocks"]) for r in calibrated),
            has_one_marker_one_english=sum(
                r["unit_markers"] == 1 and len(r["english_blocks"]) == 1
                for r in calibrated
            ),
        ),
        bindings={
            str(path.relative_to(ROOT)): H(path.read_bytes())
            for path in [
                ROOT / "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz",
                hyz / "strict_lines.jsonl.gz",
                hyz / "pieces.jsonl.gz",
                *(OLDER / f"{s}.sources.jsonl.gz" for s in ("train", "dev", "test")),
                Path(__file__).resolve(),
            ]
        },
        hyz_prior=hyz_overlap,
        verified_photos=inspected,
        bronze=bronze,
        maa=cards,
    )
    # Store new concordance and page/image addresses, without reproducing any translated answer.
    target = OUT / "catalogue.jsonl.gz"
    target.write_bytes(
        gzip.compress(
            b"".join(
                (json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode()
                for r in rows
            ),
            mtime=0,
        )
    )
    public["catalogue_sha256"] = H(target.read_bytes())
    (OUT / "qualification.json").write_text(
        json.dumps(public, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    print(public["counts"], hyz_overlap, H((OUT / "qualification.json").read_bytes()))


if __name__ == "__main__":
    main()
