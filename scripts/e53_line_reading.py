"""E53 (references/line_reading_protocol.md): reading lines that are not cut into
cells. Forty faces never seen, four passages never read, pages of 24 lines drawn by
each face with its own spacing. The reader is `ilm.lines.read_lines`.

Writes references/evidence/e53_line_reading/result.json; saved face by face.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

EVID, FONTS = ROOT / "references/evidence/e53_line_reading", ROOT / "data/fonts/latin3"
STARTS, LINES, WIDTH, WEIGHT = [5000, 9000, 13000, 17000], 24, 64, 4 / 0.07
PAIRS = {"Noto Serif": "NotoSerif%s[wdth,wght].ttf", "Noto Sans": "NotoSans%s[wdth,wght].ttf", "Open Sans": "OpenSans%s[wdth,wght].ttf", "Roboto": "Roboto%s[wdth,wght].ttf",
         "Montserrat": "Montserrat%s[wght].ttf", "Raleway": "Raleway%s[wght].ttf", "Josefin Sans": "JosefinSans%s[wght].ttf", "Crimson Pro": "CrimsonPro%s[wght].ttf",
         "Literata": "Literata%s[opsz,wght].ttf", "Newsreader": "Newsreader%s[opsz,wght].ttf", "DM Sans": "DMSans%s[opsz,wght].ttf", "Source Serif 4": "SourceSerif4%s[opsz,wght].ttf"}
FACES = {**{k: v % "" for k, v in PAIRS.items()}, **{k + " Italic": v % "-Italic" for k, v in PAIRS.items()},
         **{f"{k}{'' if s == 'Regular' else ' Italic'}": f"{f}-{s}.ttf" for k, f in (("Poppins", "Poppins"), ("Ubuntu", "Ubuntu"), ("Zilla Slab", "ZillaSlab"), ("Arvo", "Arvo"), ("DM Serif Display", "DMSerifDisplay")) for s in ("Regular", "Italic")},
         "Domine": "Domine[wght].ttf", "Quattrocento": "Quattrocento-Regular.ttf", "Oxygen": "Oxygen-Regular.ttf", "Space Grotesk": "SpaceGrotesk[wght].ttf", "Fira Code": "FiraCode[wght].ttf",
         "Overpass Mono": "OverpassMono[wght].ttf"}


def distance(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev = d.copy()
        d[0] = i
        for j, y in enumerate(b, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (x != y))
    return int(d[-1])


def main():
    torch.set_num_threads(2)
    out, partial = EVID / "result.json", EVID / "partial.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/line_reading_protocol.md", starts=STARTS, lines=LINES, width=WIDTH, faces={})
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
    reference = lines.line_slant([lines.render_line(" ".join(sample[i : i + WIDTH].split()), own) for i in range(0, len(sample), WIDTH)])
    res["reference_slant"] = reference
    for name, file in FACES.items():
        path = FONTS / file
        if name in res["faces"] or not path.exists():
            continue
        t0 = time.time()
        font = ImageFont.truetype(str(path), 28)
        pages = {}
        for start in STARTS:
            text = test[start * 64 : start * 64 + LINES * WIDTH].replace("\n", " ")
            truth = [" ".join(text[i : i + WIDTH].split()) for i in range(0, len(text), WIDTH)]
            truth = [t for t in truth if t]
            images = [lines.render_line(t, font) for t in truth]
            first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, WEIGHT, ink_mean, printed, reference=reference)
            total = sum(len(t) for t in truth)
            score = lambda R: 1 - sum(distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, R)) / total
            pages[str(start)] = dict(characters=total, slant=float(lines.line_slant(images) - reference), first=score(first), after=score(after),
                                     example=dict(text=truth[0], first="".join(vocab[x] for x in first[0]), after="".join(vocab[x] for x in after[0])))
        res["faces"][name] = dict(kind="italic" if name.endswith("Italic") else "upright", file=file, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), pages=pages, seconds=round(time.time() - t0))
        partial.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(name, [(round(p["first"], 4), round(p["after"], 4)) for p in pages.values()], res["faces"][name]["seconds"], flush=True)
    F = res["faces"]
    if len(F) < sum((FONTS / f).exists() for f in FACES.values()):
        return
    S = {}
    for kind in ("upright", "italic"):
        v = np.array([[p["first"], p["after"]] for f in F.values() if f["kind"] == kind for p in f["pages"].values()])
        S[kind] = dict(faces=sum(f["kind"] == kind for f in F.values()), pages=int(len(v)), first_median=float(np.median(v[:, 0])), first_mean=float(v[:, 0].mean()), after_median=float(np.median(v[:, 1])), after_mean=float(v[:, 1].mean()),
                       lowest_page=float(v[:, 1].min()), share_at_95_or_more=float((v[:, 1] >= 0.95).mean()), share_at_98_or_more=float((v[:, 1] >= 0.98).mean()))
    allp = np.array([[p["first"], p["after"]] for f in F.values() for p in f["pages"].values()])
    S["share_of_pages_better_at_the_end"] = float((allp[:, 1] > allp[:, 0]).mean())
    res["summary"] = S
    P = dict(upright=bool(S["upright"]["after_median"] >= 0.98 and S["upright"]["share_at_95_or_more"] >= 0.90), italic=bool(S["italic"]["after_median"] >= 0.93),
             the_page_helps=bool(S["share_of_pages_better_at_the_end"] >= 0.90), italic_a_point_below=bool(S["upright"]["after_median"] - S["italic"]["after_median"] >= 0.01))
    res["predictions"] = P
    res["decisions"] = dict(reads_lines_not_cut_into_cells=P["upright"])
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(summary=S, predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
