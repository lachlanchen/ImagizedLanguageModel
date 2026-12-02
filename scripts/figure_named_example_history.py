"""Compare actual single-stage and whole-history replies in one research plate."""

from hashlib import sha256
from io import BytesIO
import numpy as np
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
from ilm.visual_lm.dictionary_stream import strip
import json
from zipfile import ZipFile, ZIP_DEFLATED
from ilm.visual_lm.dictionary_stream import read_strip
from scripts.audit_history_routes import ink_reference
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.figure_shared_stage_reader import frame_chart
from scripts.train_named_example_history import DEST, OUT
from scripts.train_page_inventory import KEYS, pixels, sha, write_json
from scripts.train_shared_stage_reader import DEST as SHARED
from scripts.write_lexical_clause import read_page


def main():
    r = json.loads((OUT / "result.json").read_text())
    cases = DEST / "examples"
    p = Plate("Selecting_a_specimen_or_a_history", 295)
    archive = PAPER / "evidence/selected_and_complete_outputs.zip"
    rows = [
        ("Oracle requested", SHARED / "examples/zh-gain/answer1.png", 19),
        ("Bronze requested", SHARED / "examples/zh-gain/answer2.png", 37),
        ("Question", cases / "yan-named/question.png", 84),
        ("Deployed reader", cases / "yan-deployed/answer.png", 103),
        ("Named-example reader", cases / "yan-named/answer.png", 122),
    ]
    p.text(0, 0, "a   One entry, two requests for individual stages", 12, True)
    p.text(
        0,
        61,
        "b   A request for all three historical forms of a different character",
        12,
        True,
    )
    p.text(
        0,
        148,
        "c   Reading both the complete-account request and the subset request",
        12,
        True,
    )
    p.text(
        0,
        166,
        "Each frame requires twelve correct decisions. Six frames were tested in each language.",
        8.4,
    )
    pages = [cases / ("yan-" + a) for a in ("deployed", "named")]
    assert (pages[0] / "page.png").read_bytes() == (pages[1] / "page.png").read_bytes()
    assert (pages[0] / "question.png").read_bytes() == (
        pages[1] / "question.png"
    ).read_bytes()
    _, keys, vals = read_page(pages[0] / "page.png")
    ids = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    fields = {ids[k.tobytes()]: v.tobytes() for k, v in zip(keys, vals, strict=True)}
    for mode, folder, kind in zip(
        ("fragments", "named"), pages, ("full", "oracle"), strict=True
    ):
        actual = read_strip(folder / "answer.png").tobytes()
        assert actual == ink_reference(fields, "zh", kind)
        provenance = json.loads((folder / "reading.json").read_text())
        assert (
            provenance["stopped"]
            and provenance["cue_group"] == r["owner_yan"][mode]["index"]
        )
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        saved = set()
        for label, path, y in rows:
            data = path.read_bytes()
            h = sha256(data).hexdigest()
            member = h + ".png"
            if member not in saved:
                z.writestr(member, data)
                saved.add(member)
            p.strip(z, member, h, label, y)
        p.text(307, 0, "Emitted forms from reply b, enlarged", 8, True)
        full_pixels = read_strip(pages[0] / "answer.png")
        enlarged = []
        for j, label in enumerate(("Oracle", "Bronze", "Small seal")):
            sample = next(
                v for k, v in zip(keys, vals, strict=True) if ids[k.tobytes()] == j
            )
            positions = [
                n
                for n, cell in enumerate(full_pixels)
                if np.array_equal(cell[None], sample)
            ]
            assert len(positions) == 1, (label, positions)
            cell = full_pixels[positions[0] : positions[0] + 1]
            stream = BytesIO()
            strip(cell).save(stream, format="PNG")
            blob = stream.getvalue()
            h = sha256(blob).hexdigest()
            member = h + ".png"
            if member not in saved:
                z.writestr(member, blob)
                saved.add(member)
            x = 313 + 58 * j
            p.pdf.drawImage(ImageReader(BytesIO(blob)), x, p.height - 43, 32, 32)
            p.slide.shapes.add_picture(BytesIO(blob), Pt(x), Pt(11), Pt(32), Pt(32))
            p.text(x, 45, label, 7.4)
            p.sources.append(dict(archive=archive.name, member=member, sha256=h))
            enlarged.append(dict(index=positions[0], member=member))
    modes = ("fragments", "previous", "unnamed", "named")
    series = {
        label: [r["routes"][f"{m}/{l}/pairs/frame"]["correct"] for m in modes]
        for label, l in (("English", "en"), ("Chinese", "zh"))
    }
    frame_chart(
        p,
        (
            "Deployed fragments",
            "Earlier shared reader",
            "Unnamed examples",
            "Named examples",
        ),
        series,
        top=186,
    )
    p.finish()
    write_json(
        OUT / "figure.json",
        dict(
            file=p.name,
            items=p.sources,
            series=series,
            archive=sha(archive),
            result=sha(OUT / "result.json"),
            inputs=[sha(path) for _, path, _ in rows],
            enlarged=enlarged,
            examples=["prior first Chinese gain", "fixed Yan request"],
        ),
    )


if __name__ == "__main__":
    main()
