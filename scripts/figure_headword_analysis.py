"""Show exact base-and-affix recovery and the first native transitions over stripping."""
from argparse import ArgumentParser
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha


EVIDENCE = ROOT / "references/evidence"
SCORE = EVIDENCE / "derivative_head_assessment"
REPLAY = EVIDENCE / "derivative_head_replay"
INPUT = EVIDENCE / "derivative_head_only"
NAME = "Reading_the_base_and_affix_from_one_pictured_word"
RECEIPT = ROOT / "publication/ilm-nature/evidence/headword_analysis_figure.json"
ARMS = ("joint", "literal", "program", "nearest")


def material():
    score = read(SCORE / "result.json")
    replay = read(REPLAY / "result.json")
    freeze = read(INPUT / "freeze.json")
    require(file_hash(SCORE / "rows.jsonl.gz") == score["rows_sha256"], "Scored rows changed")
    require(file_hash(INPUT / "freeze.json") == score["native"] == replay["release_sha256"], "Input freeze differs")
    require(file_hash(REPLAY / "result.json") == score["strips"], "Native strip receipt differs")
    require(file_hash(INPUT / "heads.zip") == freeze["files"]["heads.zip"], "Head archive differs")
    for name, digest in replay["files"].items():
        require(file_hash(REPLAY / name) == digest, "Native replay file differs: " + name)
    ordered = ledger(SCORE / "rows.jsonl.gz")
    native = {row["id"]: row for row in ledger(REPLAY / "rows.jsonl.gz")}
    record = dict(file=NAME, score=file_hash(SCORE / "result.json"), labels=score["rows_sha256"],
                  freeze=score["native"], replay=score["strips"], details=[], cases=[],
                  table=[["Split", "Heads", "Families", "Joint edit", "Strip only", "Older edit", "Nearest"]],
                  layout=dict(width=656, height=410, labels=[],
                              table=dict(x=4, y=27, height=81, columns=[70,75,94,107,111,106,85], size=14)),
                  notes="Exact attested base plus position-marked affix, after prior word-graph family exclusion. "
                        "Original head images and native replay strips from Wiktionary analyses via Kaikki. "
                        "Abstentions have no answer pixels. WordNet 3.0 supplied candidate membership and base glosses.")
    blobs = []
    label(record, "a   Recovery of the attested base and affix from a headword", 4, 0, True)
    label(record, "b   First gain over stripping", 4, 130, True)
    label(record, "c   First loss to stripping", 337, 130, True)
    with ZipFile(INPUT / "heads.zip") as heads, ZipFile(REPLAY / "images.zip") as answers:
        def place(archive, digest, case, role, x, y):
            member = digest + ".png"
            data = archive.read(member)
            require(sha(data) == digest, "Source or emitted strip differs")
            scale = .79
            with Image.open(BytesIO(data)) as im:
                width = im.width * scale
            place_png(record["details"], blobs, case, role, member, data, x, y, scale)
            return width

        for i, (split, title) in enumerate((("dev", "Development"), ("test", "Test"))):
            clean = [r for r in ordered if r["split"] == split and r["clean"]]
            stats = score["splits"][split]["strata"]["clean"]
            counts = [sum(r["arms"][arm]["exact"] for r in clean) for arm in ARMS]
            require(counts == [stats["arms"][a]["exact_pages"] for a in ARMS], "Exact page counts differ")
            require(len({r["group"] for r in clean}) == stats["groups"], "Family count differs")
            record["table"].append([split.upper(), str(len(clean)), str(stats["groups"]), *map(str, counts)])
            first = score["splits"][split]["paired_clean"]["joint_minus_literal"]["first"]
            for j, transition in enumerate(("gain", "loss")):
                r = next(row for row in clean if row["arms"]["joint"]["exact"] == (transition == "gain")
                         and row["arms"]["literal"]["exact"] == (transition == "loss"))
                require(r["id"] == first[transition], "First clean transition differs")
                x, y = 4 + j*333, 158 + i*126
                label(record, title, x, y)
                native_row = native[r["id"]]
                require(native_row["head_png"] == r["head_png"], "Head image differs")
                label(record, "Head", x, y+24)
                place(heads, r["head_png"], r["id"], "Headword", x+76, y+23)
                for k, (arm, text) in enumerate((("joint", "Joint edit"), ("literal", "Strip only"))):
                    a = r["arms"][arm]
                    strips = native_row["arms"][arm]
                    require(a["strips"] == strips, "Native decision differs")
                    line = y + 51 + k*26
                    label(record, text, x, line)
                    if a["status"] == "abstain":
                        require(not strips, "Abstention has output")
                        label(record, "Abstained", x+76, line)
                    else:
                        width = place(answers, strips["base"], r["id"], text+" base", x+76, line-1)
                        place(answers, strips["affix"], r["id"], text+" affix", x+86+width, line-1)
                record["cases"].append(dict(split=split, transition=transition, id=r["id"], head=r["head"],
                                            recorded=[r["base"], r["affix"]], ordinal=r["ordinal"]))
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (20, 89), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
