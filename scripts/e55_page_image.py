"""E55 (references/whole_page_protocol.md): a page image at any size. A page is one
image: 24 lines drawn by a face at 18, 28, 36 or 48 pixels. The reader finds the lines,
their frame and the size of the letters (`ilm.lines.page_to_lines`) and reads them with
the line reader of E54. 36 faces never seen, one passage never read.

  python3 scripts/e55_page_image.py 0 | 1     half of the faces
  python3 scripts/e55_page_image.py           both halves present: the result

Writes references/evidence/e55_page_image/result.json; each half is saved face by face.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e53_line_reading as e53  # noqa: E402
import e54_line_cuts as e54  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

EVID, FONTS = ROOT / "references/evidence/e55_page_image", ROOT / "data/fonts/latin5"
START, LINES, WIDTH, SIZES = 15000, 24, 64, [18, 28, 36, 48]
PAIRS = {"Jost": "Jost%s[wght].ttf", "Rokkitt": "Rokkitt%s[wght].ttf", "Urbanist": "Urbanist%s[wght].ttf", "Yrsa": "Yrsa%s[wght].ttf", "Plus Jakarta Sans": "PlusJakartaSans%s[wght].ttf",
         "Red Hat Text": "RedHatText%s[wght].ttf", "Epilogue": "Epilogue%s[wght].ttf"}
STATIC = {"Atkinson Hyperlegible": "AtkinsonHyperlegible", "Be Vietnam Pro": "BeVietnamPro", "IBM Plex Sans Condensed": "IBMPlexSansCondensed", "B612": "B612", "B612 Mono": "B612Mono", "Unna": "Unna"}
FACES = {**{k: v % "" for k, v in PAIRS.items()}, **{k + " Italic": v % "-Italic" for k, v in PAIRS.items()},
         **{f"{k}{'' if s == 'Regular' else ' Italic'}": f"{f}-{s}.ttf" for k, f in STATIC.items() for s in ("Regular", "Italic")},
         "Lusitana": "Lusitana-Regular.ttf", "Martel": "Martel-Regular.ttf", "Oswald": "Oswald[wght].ttf", "Pridi": "Pridi-Regular.ttf", "Varela": "Varela-Regular.ttf", "Hind": "Hind-Regular.ttf",
         "Prata": "Prata-Regular.ttf", "Alice": "Alice-Regular.ttf", "Average": "Average-Regular.ttf", "Signika": "Signika[GRAD,wght].ttf"}


def page_image(truth, font, size):
    """A page: the lines one under another, each drawn by the face with its own spacing; ink high on a dark ground of zeros."""
    gap = int(round(1.5 * size))
    im = Image.new("L", (int(max(font.getlength(t) for t in truth)) + 2 * size, gap * len(truth) + 2 * size), 0)
    d = ImageDraw.Draw(im)
    for i, t in enumerate(truth):
        d.text((size, 2 * size + i * gap), t, font=font, fill=255, anchor="ls")
    return np.asarray(im)


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    half = int(sys.argv[1]) if len(sys.argv) > 1 else None
    names = [n for n in FACES if (FONTS / FACES[n]).exists()]
    if half is not None:
        partial = EVID / f"partial_{half}.json"
        res = json.loads(partial.read_text()) if partial.exists() else {}
        reader = Reader.load(ROOT / "models/reader_en")
        vocab, n = reader.vocab, len(reader.vocab)
        space, eps = reader.index[" "], reader.par["eps"]
        test, train = e47.text_of("test"), e47.text_of("train")
        eye = Eye(**json.loads((ROOT / "references/evidence/e40_eye_pose/design.json").read_text())["chosen"])
        own = ImageFont.truetype(FONT, 28, index=FONT_INDEX)
        protos = lines.prototype_cells(vocab, own)
        known = eye.look(protos)
        printed = protos.reshape(n, -1).max(1) > 0
        uni = np.maximum(reader.mem.unigram[2 : 2 + n].astype(np.float64), 0) * printed
        ink_mean = float((protos.reshape(n, -1).sum(1) / 255.0 * uni).sum() / uni.sum())
        sample = train[: WIDTH * 60].replace("\n", " ")
        own_lines = [" ".join(sample[i : i + WIDTH].split()) for i in range(0, len(sample), WIDTH)]
        reference = lines.line_slant([lines.render_line(t, own) for t in own_lines])
        own_height = float(np.median([lines.own_letter_height(own, t) for t in own_lines]))
        text = test[START * 64 : START * 64 + LINES * WIDTH].replace("\n", " ")
        truth = [t for t in (" ".join(text[i : i + WIDTH].split()) for i in range(0, len(text), WIDTH)) if t]
        total = sum(len(t) for t in truth)
        for name in names[half::2]:
            if name in res:
                continue
            t0 = time.time()
            pages = {}
            for size in SIZES:
                page = page_image(truth, ImageFont.truetype(str(FONTS / FACES[name]), size), size)
                images = lines.page_to_lines(page, own_height, eye, known)
                if len(images) != len(truth):  # the lines were not found: every character counts as wrong
                    pages[str(size)] = dict(lines_found=len(images), first=0.0, after=0.0)
                    continue
                first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, **e54.CHANGED)
                score = lambda R: 1 - sum(e53.distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, R)) / total
                pages[str(size)] = dict(lines_found=len(images), page_pixels=list(page.shape), first=score(first), after=score(after))
            res[name] = dict(kind="italic" if name.endswith("Italic") else "upright", file=FACES[name], sha256=hashlib.sha256((FONTS / FACES[name]).read_bytes()).hexdigest(), pages=pages, seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print(name, {s: round(p["after"], 4) for s, p in pages.items()}, res[name]["seconds"], flush=True)
        return
    F = {}
    for h in (0, 1):
        p = EVID / f"partial_{h}.json"
        if p.exists():
            F.update(json.loads(p.read_text()))
    if len(F) < len(names):
        raise SystemExit(f"{len(F)} of {len(names)} faces done")
    F = {n: F[n] for n in names}
    S = {}
    for kind in ("upright", "italic", "all"):
        rows = [f for f in F.values() if kind == "all" or f["kind"] == kind]
        S[kind] = {str(size): dict(faces=len(rows), median=float(np.median([f["pages"][str(size)]["after"] for f in rows])), mean=float(np.mean([f["pages"][str(size)]["after"] for f in rows])),
                                   share_at_95_or_more=float(np.mean([f["pages"][str(size)]["after"] >= 0.95 for f in rows])), lowest=float(min(f["pages"][str(size)]["after"] for f in rows))) for size in SIZES}
    med = [S["all"][str(s)]["median"] for s in SIZES]
    P = dict(every_size=bool(all(S["all"][str(s)]["median"] >= 0.985 for s in (28, 36, 48)) and S["all"]["18"]["median"] >= 0.96),
             sizes_agree=bool(max(S["all"][str(s)]["median"] for s in (28, 36, 48)) - min(S["all"][str(s)]["median"] for s in (28, 36, 48)) <= 0.01),
             small_print_is_worse=bool(S["all"]["18"]["mean"] < min(S["all"][str(s)]["mean"] for s in (28, 36, 48))))
    res = dict(protocol="references/whole_page_protocol.md", start=START, lines=LINES, width=WIDTH, sizes=SIZES, faces=F, summary=S, predictions=P, decisions=dict(reads_a_page_image_at_any_size=P["every_size"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(medians=dict(zip(SIZES, med)), summary=S["all"], predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
