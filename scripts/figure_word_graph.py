"""Replay the first eligible open examples and compare their original pixels in the article."""

import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from pptx.util import Pt
from reportlab.lib.utils import ImageReader
import torch

from ilm.visual_lm.dictionary_stream import strip
from scripts.etym.word_graph import MODEL, PROMPTS, RESULT, ROOT, WORK
from scripts.figure_book_order_prior import Plate
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered
from scripts.write_word_graph import GraphWriter


def main():
    torch.set_num_threads(2)
    with gzip.open(WORK / "predictions.jsonl.gz", "rt") as f:
        sample = {}
        for line in f:
            r = json.loads(line)
            if r["arm"] != "linked" or r["source"] != "wiktionary":
                continue
            if r["mode"] == "evidence" and r["form"] == "new":
                sample.setdefault("card", r)
            if r["mode"] == "bank" and r["rel"] == "ancestor":
                sample.setdefault("hit" if r["rank"] == 1 else "miss", r)
            if len(sample) == 3:
                break

    writer = GraphWriter()
    package = MODEL / "example"
    package.mkdir(exist_ok=True)
    archive = ROOT / "publication/ilm-nature/evidence/word_graph_samples.zip"
    record = sample["card"]
    images = {}

    def png(key, ink):
        out = BytesIO()
        strip(ink).save(out, format="PNG")
        images[key + ".png"] = out.getvalue()

    head = rendered(record["head"])
    png("subject", head)
    keys = []
    values = []
    rows = []
    for i, (rel, target) in enumerate(record["card"]):
        keys.append(rendered(PROMPTS[rel][0]))
        values.append(rendered(target))
        png(f"key{i}", keys[-1])
        png(f"value{i}", values[-1])
        rows.append(dict(key=f"key{i}.png", target=f"value{i}.png"))
    for i, rel in enumerate(record["relations"]):
        for form, j in [("familiar", 1), ("new", 3)]:
            request = rendered(PROMPTS[rel][j])
            png(f"q-{form}{i}", request)
            _, output = writer.select(head, request, values, keys)
            expected = record["target" if j == 1 else "pred"][i]
            assert np.array_equal(output, rendered(expected))
            png(f"out-{form}{i}", output)
    write_json(package / "card.json", dict(subject="subject.png", rows=rows))
    for name, data in images.items():
        (package / name).write_bytes(data)
    for name in ("hit", "miss"):
        r = sample[name]
        head = rendered(r["head"])
        request = rendered(PROMPTS["ancestor"][3])
        values = [rendered(t) for t in r["options"]]
        _, answer = writer.select(head, request, values)
        assert np.array_equal(answer, rendered(r["pred"]))
        for key, ink in [
            ("head", head),
            ("target", rendered(r["target"])),
            ("actual", answer),
        ]:
            png(name + "-" + key, ink)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for name, blob in images.items():
            z.writestr(name, blob)
        z.writestr("cases.json", json.dumps(sample, ensure_ascii=False))
    plate = Plate("Reading_lexical_relations", 282)

    def place(name, x, y, width, scale=0.64):
        member = name + ".png"
        blob = images[member]
        with Image.open(BytesIO(blob)) as pic:
            w, h = pic.size
        scale = min(scale, width / w)
        w *= scale
        h *= scale
        plate.pdf.drawImage(ImageReader(BytesIO(blob)), x, plate.height - y - h, w, h)
        plate.slide.shapes.add_picture(BytesIO(blob), Pt(x), Pt(y), Pt(w), Pt(h))
        plate.sources.append(
            dict(member=member, archive=archive.name, sha256=sha256(blob).hexdigest())
        )

    plate.text(0, 0, "a   Two questions about the same pictured word", 11, True)
    plate.text(0, 20, "Headword", 8, True)
    place("subject", 74, 15, 117)
    for x, t in [
        (0, "Requested field"),
        (128, "Attested answer"),
        (245, "Familiar wording"),
        (374, "Reworded request"),
    ]:
        plate.text(x, 42, t, 8, True)
    for i, rel in enumerate(record["relations"]):
        y = 59 + 22 * i
        plate.text(0, y + 2, PROMPTS[rel][0].capitalize(), 9)
        place(f'value{[k for k,t in record["card"]].index(rel)}', 128, y, 110)
        place(f"out-familiar{i}", 245, y, 115)
        place(f"out-new{i}", 374, y, 114)
    plate.text(
        0, 112, "b   Selecting an ancestral form among unlabelled pictures", 11, True
    )
    for x, t in [
        (0, "Case"),
        (73, "Headword"),
        (195, "Attested ancestor"),
        (333, "Selected image"),
    ]:
        plate.text(x, 132, t, 8, True)
    for i, (name, label) in enumerate([("hit", "Correct"), ("miss", "Incorrect")]):
        y = 147 + 22 * i
        plate.text(0, y + 2, label, 9)
        for key, x, width in [
            ("head", 73, 106),
            ("target", 195, 120),
            ("actual", 333, 155),
        ]:
            place(name + "-" + key, x, y, width)
    free = archive.with_name("word_graph_continuations.zip")
    free_receipt = json.loads((RESULT / "free_replay.json").read_text())
    assert sha256(free.read_bytes()).hexdigest() == free_receipt["archive"]
    plate.text(0, 198, "c   Free continuation after reading the books", 11, True)
    with ZipFile(free) as z:
        for row, (key, label) in enumerate(
            [
                ("prefix", "Input"),
                ("target", "Published continuation"),
                ("actual", "Free model output"),
            ]
        ):
            x = 128
            y = 216 + row * 22
            plate.text(0, y + 3, label, 8, True)
            member = f"0/{key}.png"
            blob = z.read(member)
            with Image.open(BytesIO(blob)) as im:
                w, h = im.size
            scale = min(0.66, 354 / w)
            w *= scale
            h *= scale
            plate.pdf.drawImage(
                ImageReader(BytesIO(blob)), x, plate.height - y - h, w, h
            )
            plate.slide.shapes.add_picture(BytesIO(blob), Pt(x), Pt(y), Pt(w), Pt(h))
            plate.sources.append(
                dict(member=member, archive=free.name, sha256=sha256(blob).hexdigest())
            )
    plate.finish()
    write_json(
        RESULT / "figure.json",
        dict(
            file=plate.name,
            items=plate.sources,
            archive=sha256(archive.read_bytes()).hexdigest(),
            selection="First two-field reworded open card and first correct and incorrect open ancestral-form panel, in frozen linked replay order.",
        ),
    )


if __name__ == "__main__":
    main()
