"""Make an editable paper figure with verified glyph strips from the released CPU writers."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader

from scripts.figure_book_order_prior import Plate
from scripts.replay_dictionary_stream import REPLAYS
from scripts.etym.dictionary_stream import RESULTS
from scripts.train_dictionary_parts import write_json


def main():
    results = json.loads((RESULTS / "replay.json").read_text())
    queries = json.loads((RESULTS / "questions.json").read_text())["test"]
    plate = Plate("Reading_dictionary_stream", 204)

    def place(z, name, x, y, space, max_scale):
        data = z.read(name)
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
        scale = min(max_scale, space / w)
        w, h = w * scale, h * scale
        plate.pdf.drawImage(ImageReader(BytesIO(data)), x, plate.height - y - h, w, h)
        plate.slide.shapes.add_picture(BytesIO(data), Pt(x), Pt(y), Pt(w), Pt(h))
        plate.sources.append(
            dict(archive=REPLAYS.name, member=name, sha256=sha256(data).hexdigest())
        )

    with ZipFile(REPLAYS) as z:
        plate.text(
            0, 0, "a   Reading dictionary entries under reworded requests", 11, True
        )
        plate.text(0, 20, "Request", 8, True)
        plate.text(257, 20, "Attested answer", 8, True)
        plate.text(375, 20, "Written answer", 8, True)
        for i, sample in enumerate(
            sorted(results["examples"], key=lambda x: (x["lang"], not x["good"]))
        ):
            g = sample["lang"]
            k = sample["component"]
            which = int(sample["probe"][-1]) - 1
            label = (
                queries[g][k][which]
                if g == "en"
                else [
                    "What original meaning does this record give?",
                    "Which phonetic component does this record use?",
                ][k]
            )
            y = 34 + i * 22
            plate.text(0, y + 4, label, 8.4)
            place(z, sample["prefix"] + f"-target{k}.png", 257, y, 115, 0.59)
            place(z, sample["prefix"] + f"-out{k}.png", 375, y, 116, 0.59)
        plate.text(
            0,
            129,
            "b   Continuing an English etymology without the entry or a reference answer",
            11,
            True,
        )
        for j, (label, file) in enumerate(
            [
                ("Prefix", "prefix"),
                ("Attested continuation", "target"),
                ("Written continuation", "output"),
            ]
        ):
            y = 146 + 18 * j
            plate.text(0, y + 3, label, 8.5)
            place(z, "continuation-" + file + ".png", 121, y, 368, 0.55)
    plate.finish()
    write_json(
        RESULTS / "figure.json",
        dict(file=plate.name, items=plate.sources, archive=results["archive"]),
    )


if __name__ == "__main__":
    main()
