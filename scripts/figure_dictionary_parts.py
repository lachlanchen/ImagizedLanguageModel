"""Build the current lexical figure from the archived physical input and output rasters."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from scripts.figure_book_order_prior import Plate
from scripts.adapt_dictionary_typefaces import ARCHIVE
from scripts.train_dictionary_parts import EVID, write_json


def main():
    data = json.loads((EVID / "adaptation.json").read_text())
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == data["pixels"]
    plate = Plate("Reading_dictionary_parts", 207)
    plate.text(1, 1, "Printed headwords and their written parts", 12, True)
    for x, title in [
        (0, "Held example"),
        (116, "Headword image"),
        (247, "Attested part"),
        (377, "Model output"),
    ]:
        plate.text(x, 25, title, 9, True)
    examples = []
    with ZipFile(ARCHIVE) as z:
        rows = [json.loads(line) for line in z.open("predictions.jsonl")]
        for i, (domain, correct) in enumerate(
            [("en", True), ("en", False), ("zh", True), ("zh", False)]
        ):
            row = next(
                r
                for r in rows
                if r["condition"] == domain + "-transfer"
                and (r["reference"] == r["two_faces"]) == correct
            )
            y = 47 + i * 39
            plate.text(
                0,
                y + 8,
                ("English" if domain == "en" else "Chinese")
                + ("   correct" if correct else "   error"),
                9,
            )
            for x, k in [(101, "source"), (219, "reference"), (346, "two_faces")]:
                path = "ink/" + row[k] + ".png"
                blob = z.read(path)
                wid, ht = 112, 25
                plate.pdf.drawImage(
                    ImageReader(BytesIO(blob)), x, plate.height - y - ht, wid, ht
                )
                plate.slide.shapes.add_picture(
                    BytesIO(blob), Pt(x), Pt(y), Pt(wid), Pt(ht)
                )
                plate.sources.append(
                    {
                        "archive": ARCHIVE.name,
                        "member": path,
                        "sha256": sha256(blob).hexdigest(),
                    }
                )
            examples.append(
                {
                    k: row[k]
                    for k in [
                        "condition",
                        "word",
                        "part",
                        "two_faces_part",
                        "one_face_part",
                        "source",
                        "reference",
                        "two_faces",
                    ]
                }
            )
    plate.finish()
    write_json(
        EVID / "figure.json",
        dict(
            file=plate.name,
            archive=data["pixels"],
            items=plate.sources,
            examples=examples,
        ),
    )


if __name__ == "__main__":
    main()
