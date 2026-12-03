"""Compare actual autonomous notes to their pictured clauses and the edition."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/duan_glyph_writer"
NAME = "Writing_a_note_from_one_pictured_clause"
RECEIPT = EV / "duan_writer_article_figure.json"
ARMS = ("local", "global", "exchanged")
COLUMNS = [308, 105, 108, 127]


def material():
    score = read(PUBLIC / "score.json")
    reading = read(PUBLIC / "reading.json")
    packet = read(PUBLIC / "blind/packet.json")
    freeze = read(PUBLIC / "freeze.json")
    require(file_hash(PUBLIC / "freeze.json") == score["freeze_sha256"] == reading["freeze_sha256"], "Writer freeze differs")
    for file, digest in {**freeze["files"], "blind/packet.json": reading["packet_sha256"],
                         "blind/ballot.json": reading["ballot_sha256"], "review_key.json": reading["key_sha256"],
                         "blind/images.zip": packet["images_sha256"]}.items():
        require(file_hash(PUBLIC / file) == digest, f"Writer archive differs: {file}")
    table = [["Outcome", "Original clause", "Corpus only", "Exchanged clause"]]
    for label, field in (("Learned stop (1,157 clauses)", "eos"), ("Complete match (999 linked clauses)", "exact")):
        counts = [sum(c["arms"][a]["stop"] == "eos" if field == "eos" else c["arms"][a]["exact"]
                      for c in score["cases"] if field == "eos" or c["target_ids"]) for a in ARMS]
        require(counts == [score["arms"][a][field] for a in ARMS], "Generation summary differs")
        table.append([label, *map(str, counts)])
    for label, field in (("Material support (24 clauses)", "supported_material_explanation"),
                         ("Any unsupported claim (24 clauses)", "unsupported_content")):
        counts = [sum(j[field] for j in reading["judgments"] if j["arm"] == a) for a in ARMS]
        require(counts == [reading["all"][a][field] for a in ARMS], "Masked summary differs")
        table.append([label, *map(str, counts)])
    labels = [["a   Free writing from one clause", 4, 0, 645, 22, 17, "heading"],
              ["b   Two clauses of yan, outside the test", 4, 174, 645, 22, 17, "heading"],
              ["Pictured clause", 4, 202, 198, 18, 13, "axis"],
              ["Writer's note", 272, 202, 160, 18, 13, "axis"],
              ["Edition's pronunciation note", 463, 202, 190, 18, 13, "axis"],
              ["c   Two held clauses with credited content", 4, 308, 640, 22, 17, "heading"],
              ["Pictured clause", 4, 337, 160, 18, 13, "axis"], ["Writer's note", 194, 337, 162, 18, 13, "axis"],
              ["Edition's note", 378, 337, 170, 18, 13, "axis"]]
    details, blobs = [], []

    def add(case, label, member, data, x, y, scale):
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
        details.append(dict(case=case, label=label, member=member, display_sha256=sha(data),
                            original_size=[w, h], box_css=[x, y, scale*w, scale*h]))
        blobs.append(data)

    demo = read(PUBLIC.parent / "duan_commentary/score.json")["specimens"]
    for n, top in ((1, 230), (2, 270)):
        roles = [("Pictured clause", f"models/duan_commentary/examples/yan-{n}/reply.png", 4, 0.77),
                 ("Writer's note", f"models/duan_glyph_writer/examples/yan-{n}/comment.png", 272, 0.70)]
        if n == 2:
            roles.append(("Edition", "models/duan_commentary/examples/yan-2/note.png", 463, 0.72))
        spec = demo[f"demo_00{n-1}"]
        for label, path, x, scale in roles:
            data = (ROOT / path).read_bytes()
            if label != "Writer's note":
                expected = spec["images"]["linked_clause" if label == "Pictured clause" else "note"]
                require(sha(data) == expected["sha256"], "Reserved source differs from original edition PNG")
            add(spec["id"], label, path, data, x, top, scale)

    cards = {c["id"]: c for c in packet["cards"]}
    credited = {j["source_id"]: j for j in reading["judgments"] if j["arm"] == "local" and j["supported_material_explanation"]}
    with ZipFile(PUBLIC / "blind/images.zip") as review_images, ZipFile(PUBLIC / "pixels.zip") as primary:
        for partial, top in ((True, 365), (False, 409)):
            case = next(c for c in score["cases"] if c["id"] in credited and credited[c["id"]]["unsupported_content"] == partial)
            card = cards[credited[case["id"]]["id"]]
            (reference,) = card["authentic_notes"]
            for label, member, x, scale, original in (
                ("Pictured clause", card["lemma_png"], 4, 0.74, case["source"]),
                ("Writer's note", card["answer_png"], 194, 0.74, case["arms"]["local"]["png"]),
                ("Edition", reference["image"], 378, 0.65, None),
            ):
                data = review_images.read(member)
                require(sha(data) + ".png" == member, "Review PNG differs")
                if original is not None:
                    require(data == primary.read(original + ".png"), "Review and original emission differ")
                add(case["id"], label, member, data, x, top, scale)
    return dict(file=NAME, score=file_hash(PUBLIC / "score.json"), reading=file_hash(PUBLIC / "reading.json"),
                freeze=score["freeze_sha256"], ballot=reading["ballot_sha256"], details=details, table=table,
                layout=dict(width=656,height=438,labels=labels,table=dict(x=4,y=29,height=129,columns=COLUMNS,size=13)),
                notes="Uncropped original images. Xu Shen, Shuowen Jiezi and Duan Yucai, Shuowen Jiezi Zhu "
                      "(1815), CJKVI digital transcription. Reserved exemplars and source-ordered masked cases."), blobs


def publish(build=False):
    record, blobs = material()
    options = dict(columns=COLUMNS, left=4, numeric_y=(24, 120))
    if build:
        with TemporaryDirectory(prefix="ilm-duan-writer-plate-") as temp:
            stage = Path(temp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Writer figure receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
