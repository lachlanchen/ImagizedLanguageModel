"""Figure: lines read without being cut into cells (E54). The first three lines of the
first test passage of E54, drawn by two faces of that test with their own spacing (the
first family of its list, upright and italic), read by `ilm.lines.read_lines` with the
settings of E54 from the whole 24-line page. Under each line image: the first reading and the end reading.
Blue: as in the text. Orange: not. Writes figures/lines.png and figures/lines.json.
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
from ilm import lines  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from ilm.reader import FONT, FONT_INDEX, Reader  # noqa: E402

SHOW = ["Merriweather", "Merriweather Italic"]
MONO, SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BLUE, ORANGE, GREY = (8, 48, 107), (201, 84, 26), (110, 110, 110)


def marked(d, x, y, got, truth, font):
    """Write `got`, colouring the characters that are not in `truth` at their place (by alignment)."""
    ok = [False] * len(got)
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, got, truth, autojunk=False).get_opcodes():
        if tag == "equal":
            for i in range(a0, a1):
                ok[i] = True
    for i, c in enumerate(got):
        d.text((x + i * 14.4, y), c, font=font, fill=BLUE if ok[i] else ORANGE)


def main():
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
    sample = train[: e53.WIDTH * 60].replace("\n", " ")
    reference = lines.line_slant([lines.render_line(" ".join(sample[i : i + e53.WIDTH].split()), own) for i in range(0, len(sample), e53.WIDTH)])
    start = e54.STARTS[0]
    text = test[start * 64 : start * 64 + e53.LINES * e53.WIDTH].replace("\n", " ")
    truth = [t for t in (" ".join(text[i : i + e53.WIDTH].split()) for i in range(0, len(text), e53.WIDTH)) if t]
    mono, label = ImageFont.truetype(MONO, 24), ImageFont.truetype(SANS, 22)
    band, head, width = 32 + 2 * 34 + 14, 40, 110 + 64 * 14.4 + 30
    sheet = Image.new("RGB", (int(width), len(SHOW) * (head + 3 * band) + 6), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    out = {}
    for k, name in enumerate(SHOW):
        font = ImageFont.truetype(str(e54.FONTS / e54.FACES[name]), 28)
        images = [lines.render_line(t, font) for t in truth]
        first, after = lines.read_lines(images, eye, known, reader.mem, eps, n, space, e53.WEIGHT, ink_mean, printed, reference=reference, **e54.CHANGED)
        total = sum(len(t) for t in truth)
        score = lambda R: 1 - sum(e53.distance(t, "".join(vocab[x] for x in sg)) for t, sg in zip(truth, R)) / total
        out[name] = dict(first=score(first), after=score(after))
        y = 4 + k * (head + 3 * band)
        d.text((8, y), f"{name}: {100 * score(first):.1f}% of the page's characters right at first reading, {100 * score(after):.1f}% at the end", font=label, fill=(0, 0, 0))
        y += head
        for row in range(3):
            im = Image.fromarray(255 - images[row])
            scale = min(1.0, (width - 120) / im.size[0])
            sheet.paste(im.resize((int(im.size[0] * scale), int(32 * scale)), Image.LANCZOS).convert("RGB"), (110, y))
            d.text((8, y + 4), "the line", font=label, fill=GREY)
            for line, (tag, got) in enumerate((("first", first[row]), ("end", after[row]))):
                d.text((8, y + 36 + line * 34), tag, font=label, fill=GREY)
                marked(d, 110, y + 34 + line * 34, "".join(vocab[x] for x in got), truth[row], mono)
            y += band
    sheet.save(HERE / "figures/lines.png")
    (HERE / "figures/lines.json").write_text(json.dumps(out, indent=1) + "\n")
    print(sheet.size, out)


if __name__ == "__main__":
    main()
