"""E56 (references/camera_page_protocol.md): a page as a camera gives it. A page of 24
lines is drawn by a face at 36 pixels and photographed by a fixed program at four
levels (turned, blurred, shaded from one corner, with grain). The reader is given the
grey image and nothing else: `ilm.lines.photograph_to_lines`, then the line reader of
E54 with specks passed over. 50 faces never seen, one passage never read. Control: the
reader of E55 on the same images.

Run as two halves (`e56_camera_page.py 0` and `1`), then without an argument to
assemble. Writes references/evidence/e56_camera_page/result.json; saved face by face.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e53_line_reading as e53  # noqa: E402
import e54_line_cuts as e54  # noqa: E402
import e55_page_image as e55  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

EVID = ROOT / "references/evidence/e56_camera_page"
FONTS = ROOT / "data/fonts/latin6"
START, LINES, WIDTH, SIZE, DIRT = 19000, 24, 64, 36, 0.04
PAPER, PRINT = 225.0, 30.0
LEVELS = {"clean": dict(), "mild": dict(tilt=1.0, blur=0.6, grain=6, shade=0.15), "medium": dict(tilt=-2.0, blur=1.0, grain=12, shade=0.30),
          "heavy": dict(tilt=3.5, blur=1.5, grain=20, shade=0.45)}


def camera(ink, tilt=0.0, blur=0.0, grain=0.0, shade=0.0, seed=0):
    """A grey photograph of a page of ink: paper 225, print 30; turned by `tilt` degrees, blurred by a Gaussian of
    width `blur`, darkened from the top left corner to the bottom right by up to the share `shade`, with normal grain."""
    rng = np.random.default_rng(seed)
    im = Image.fromarray((PAPER - (ink.astype(np.float32) / 255.0) * (PAPER - PRINT)).astype(np.uint8))
    if tilt:
        im = im.rotate(tilt, resample=Image.BICUBIC, expand=True, fillcolor=int(PAPER))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, np.float32)
    if shade:
        h, w = a.shape
        yy, xx = np.mgrid[0:h, 0:w]
        a = a * (1 - shade * (xx / w + yy / h) / 2)
    if grain:
        a = a + rng.normal(0, grain, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def faces():
    """The faces that arrived, in the order of the fixed list: (name, file, sha256)."""
    f = json.loads((FONTS / "fetched.json").read_text())
    out = []
    for path in f["list"]:
        file = path.split("/")[-1]
        if file in f["fetched"]:
            out.append((file.split("[")[0].replace(".ttf", "").replace("-Regular", ""), file, f["fetched"][file]["sha256"]))
    return out


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    F = faces()
    half = int(sys.argv[1]) if len(sys.argv) > 1 else None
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
        sense = lines.sense_of_first_lines(eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, dirt=DIRT)
        text = test[START * 64 : START * 64 + LINES * WIDTH].replace("\n", " ")
        truth = [t for t in (" ".join(text[i : i + WIDTH].split()) for i in range(0, len(text), WIDTH)) if t]
        total = sum(len(t) for t in truth)
        score = lambda R: 1 - sum(e53.distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, R)) / total
        for k, (name, file, sha) in enumerate(F):
            if k % 2 != half or name in res:
                continue
            t0 = time.time()
            page = e55.page_image(truth, ImageFont.truetype(str(FONTS / file), SIZE), SIZE)
            pages = {}
            for level, kw in LEVELS.items():
                gray = camera(page, seed=k, **kw)
                images, seen = lines.photograph_to_lines(gray, own_height, eye, known, sense, details=True)
                rec = dict(lines_found=len(images), grain=seen["grain"], tilt_measured=seen["tilt"], tilt_error=abs(seen["tilt"] + kw.get("tilt", 0.0)), floor=seen["floor"], floors=seen["floors"])
                if len(images) != len(truth):  # the lines were not found: every character counts as wrong
                    rec.update(first=0.0, after=0.0)
                else:
                    first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, dirt=DIRT, **e54.CHANGED)
                    rec.update(first=score(first), after=score(after))
                # control: the reader of E55, ink as the share by which a pixel is darker than paper
                ink = (np.clip((PAPER - gray.astype(np.float32)) / PAPER, 0, 1) * 255).astype(np.uint8)
                plain = lines.page_to_lines(ink, own_height, eye, known)
                if len(plain) != len(truth):
                    rec["control"] = dict(lines_found=len(plain), after=0.0)
                else:
                    _, after = lines.read_lines(plain, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, **e54.CHANGED)
                    rec["control"] = dict(lines_found=len(plain), after=score(after))
                pages[level] = rec
            res[name] = dict(kind="italic" if "Italic" in file else "upright", file=file, sha256=sha, seed=k, pages=pages, seconds=round(time.time() - t0))
            partial.write_text(json.dumps(res, indent=1) + "\n")
            print(name, {lv: round(p["after"], 4) for lv, p in pages.items()}, {lv: round(p["control"]["after"], 3) for lv, p in pages.items()}, res[name]["seconds"], flush=True)
        return
    R = {}
    for h in (0, 1):
        R.update(json.loads((EVID / f"partial_{h}.json").read_text()))
    if len(R) != len(F):
        raise SystemExit(f"{len(R)} of {len(F)} faces done")
    R = {name: R[name] for name, _, _ in F}

    def stats(v):
        v = np.asarray(v)
        return dict(median=float(np.median(v)), mean=float(v.mean()), lowest=float(v.min()), at_95_or_more=float((v >= 0.95).mean()), below_90=float((v < 0.90).mean()), pages=int(len(v)))

    S = {}
    for lv in LEVELS:
        P = [r["pages"][lv] for r in R.values()]
        S[lv] = dict(all=stats([p["after"] for p in P]), first=stats([p["first"] for p in P]),
                     upright=stats([r["pages"][lv]["after"] for r in R.values() if r["kind"] == "upright"]), italic=stats([r["pages"][lv]["after"] for r in R.values() if r["kind"] == "italic"]),
                     lines_found=float(np.mean([p["lines_found"] == LINES for p in P])), tilt_error_largest=float(max(p["tilt_error"] for p in P)), floor_mean=float(np.mean([p["floor"] for p in P if p["floor"] is not None])),
                     floor_counts={str(f): int(sum(p["floor"] == f for p in P)) for f in (0.2, 0.3, 0.4, 0.5)}, grain_measured_median=float(np.median([p["grain"] for p in P])),
                     control=dict(stats([p["control"]["after"] for p in P]), lines_found=float(np.mean([p["control"]["lines_found"] == LINES for p in P]))))
    damaged = ("mild", "medium", "heavy")
    P = dict(clean_mild_medium=bool(all(S[lv]["all"]["median"] >= 0.98 and S[lv]["all"]["at_95_or_more"] >= 0.90 for lv in ("clean", "mild", "medium"))),
             heavy_median=bool(S["heavy"]["all"]["median"] >= 0.93),
             heavy_shortfall=bool(S["heavy"]["all"]["below_90"] >= 0.10),
             tilt_within_a_quarter_degree=bool(all(S[lv]["tilt_error_largest"] <= 0.25 for lv in damaged)),
             floor_follows_damage=bool(S["heavy"]["floor_mean"] > S["clean"]["floor_mean"]),
             control_reads_nothing=bool(np.mean([r["pages"][lv]["control"]["lines_found"] == LINES for r in R.values() for lv in damaged]) < 0.10),
             clean_not_harmed=bool(S["clean"]["all"]["median"] >= S["clean"]["control"]["median"] - 0.005))
    fetched = json.loads((FONTS / "fetched.json").read_text())
    res = dict(protocol="references/camera_page_protocol.md", start=START, lines=LINES, width=WIDTH, size=SIZE, dirt=DIRT, paper=PAPER, print=PRINT, levels=LEVELS, fonts=dict(source=fetched["source"], listed=fetched["list"], failed=fetched["failed"]),
               faces=R, summary=S, predictions=P, decisions=dict(reads_a_page_as_this_camera_gives_it=P["clean_mild_medium"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(summary={lv: dict(median=S[lv]["all"]["median"], at_95=S[lv]["all"]["at_95_or_more"], below_90=S[lv]["all"]["below_90"], control=S[lv]["control"]["median"]) for lv in LEVELS}, predictions=P, decisions=res["decisions"])))


if __name__ == "__main__":
    main()
