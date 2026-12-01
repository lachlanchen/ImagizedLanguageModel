"""Figure: a page as a camera gives it (E56). One face of the test, chosen by a fixed
rule (the face whose medium page is the median of the test's faces; the earlier in the
list on a tie), at the medium and the heavy level. For each: the top of the photograph
as given to the reader; the same part after the reader has measured the page's light,
grain and tilt and made the strokes solid at the floor it kept; and its reading of the
first four lines. Blue: as in the text. Orange: not. The reading is made again here by
the same code and must equal the registered number, or the script stops.
Writes figures/camera.png and figures/camera.json.
"""

import difflib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47  # noqa: E402
import e53_line_reading as e53  # noqa: E402
import e54_line_cuts as e54  # noqa: E402
import e55_page_image as e55  # noqa: E402
import e56_camera_page as e56  # noqa: E402
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

MONO, SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BLUE, ORANGE, GREY = (8, 48, 107), (201, 84, 26), (110, 110, 110)
SHOWN, CROP_H, CROP_W, STEP = 4, 290, 1240, 14.4
WORDS = {"medium": "turned 2°, blurred, shaded, grainy", "heavy": "turned 3.5°, blurred more, shaded more, grainier"}


def marked(d, x, y, got, truth, font):
    ok = [False] * len(got)
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, got, truth, autojunk=False).get_opcodes():
        if tag == "equal":
            for i in range(a0, a1):
                ok[i] = True
    for i, c in enumerate(got):
        d.text((x + i * STEP, y), c, font=font, fill=BLUE if ok[i] else ORANGE)


def main():
    res = json.loads((ROOT / "references/evidence/e56_camera_page/result.json").read_text())
    F = e56.faces()
    acc = np.array([res["faces"][name]["pages"]["medium"]["after"] for name, _, _ in F])
    k = int(np.argsort(acc, kind="stable")[(len(acc) - 1) // 2])  # the median face at the medium level
    name, file, _ = F[k]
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
    sample = train[: e56.WIDTH * 60].replace("\n", " ")
    own_lines = [" ".join(sample[i : i + e56.WIDTH].split()) for i in range(0, len(sample), e56.WIDTH)]
    reference = lines.line_slant([lines.render_line(t, own) for t in own_lines])
    own_height = float(np.median([lines.own_letter_height(own, t) for t in own_lines]))
    sense = lines.sense_of_first_lines(eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, dirt=e56.DIRT)
    text = test[e56.START * 64 : e56.START * 64 + e56.LINES * e56.WIDTH].replace("\n", " ")
    truth = [t for t in (" ".join(text[i : i + e56.WIDTH].split()) for i in range(0, len(text), e56.WIDTH)) if t]
    total = sum(len(t) for t in truth)
    page = e55.page_image(truth, ImageFont.truetype(str(e56.FONTS / file), e56.SIZE), e56.SIZE)
    mono, label, bold = ImageFont.truetype(MONO, 24), ImageFont.truetype(SANS, 22), ImageFont.truetype(SANS.replace("Sans.ttf", "Sans-Bold.ttf"), 22)
    left, head, gap = 176, 38, 12
    block = head + 2 * (CROP_H + gap) + SHOWN * 34 + 26
    sheet = Image.new("RGB", (left + CROP_W + 16, 2 * block + 4), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    out = dict(face=name, file=file, rule="median face at the medium level", levels={})
    for b, level in enumerate(("medium", "heavy")):
        gray = e56.camera(page, seed=k, **e56.LEVELS[level])
        images, seen = lines.photograph_to_lines(gray, own_height, eye, known, sense, details=True)
        found = len(images) == len(truth)  # the registered rule: a page whose 24 lines are not all found scores zero
        after, got = None, 0.0
        if found:
            first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, dirt=e56.DIRT, **e54.CHANGED)
            got = 1 - sum(e53.distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, after)) / total
        registered = res["faces"][name]["pages"][level]["after"]
        if abs(got - registered) > 1e-12:
            raise SystemExit(f"{name} {level}: read {got} here, registered {registered}")
        cleaned = lines.level(lines.clean_page(gray, floor=seen["floor"], quiet=0.04, ramp=0.3), seen["tilt"])
        y = 2 + b * block
        d.text((8, y + 4), f"{level}", font=bold, fill=(0, 0, 0))
        d.text((left, y + 4), f"{WORDS[level]}: {100 * got:.1f}% of the page's {total:,} characters read right" if found else f"{WORDS[level]}: the reader found {len(images)} lines where there are {len(truth)}; by the registered rule the page scores zero", font=label, fill=(0, 0, 0))
        y += head
        for tag, im in ((("as given", "to the reader"), gray), (("as the reader", "sees it"), 255 - cleaned)):
            crop = np.full((CROP_H, CROP_W), 255, np.uint8)
            part = im[:CROP_H, :CROP_W]
            crop[: part.shape[0], : part.shape[1]] = part
            sheet.paste(Image.fromarray(crop).convert("RGB"), (left, y))
            d.rectangle([left, y, left + CROP_W - 1, y + CROP_H - 1], outline=(200, 200, 200))
            d.text((8, y + 6), tag[0], font=label, fill=GREY)
            d.text((8, y + 32), tag[1], font=label, fill=GREY)
            y += CROP_H + gap
        d.text((8, y + 2), "its reading", font=label, fill=GREY)
        if found:
            for row in range(SHOWN):
                marked(d, left, y + row * 34, "".join(vocab[x] for x in after[row]), truth[row], mono)
        else:
            d.text((left, y + 2), "(none: the lines were not all found)", font=label, fill=ORANGE)
        out["levels"][level] = dict(after=got, lines_found=len(images), tilt_measured=seen["tilt"], floor=seen["floor"], grain_measured=seen["grain"],
                                    shown_wrong=int(sum(e53.distance(truth[r], "".join(vocab[x] for x in after[r])) for r in range(SHOWN))) if found else None, shown_characters=int(sum(len(truth[r]) for r in range(SHOWN))))
    sheet.save(HERE / "figures/camera.png")
    (HERE / "figures/camera.json").write_text(json.dumps(out, indent=1) + "\n")
    print(sheet.size, out)


if __name__ == "__main__":
    main()
