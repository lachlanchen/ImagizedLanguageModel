"""Trace the first TEST gain and loss to the masked hand copies and exemplar outputs."""

from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
WRITER = EVIDENCE / "obimd_sign_pair"
REVIEW = EVIDENCE / "obimd_sign_pair_assessment"
DATA = EVIDENCE / "obimd_gap_data"
RECEIPT = EV / "obimd_restoration_figure.json"
NAME = "Restoring_two_signs_in_oracle_bone_hand_copies"


def material():
    freeze = file_hash(WRITER / "freeze.json")
    recount = read(REVIEW / "recount.json")
    require(freeze == recount["freeze_sha256"], "Independent recount used another freeze")
    for name, digest in read(WRITER / "freeze.json")["files"].items():
        require(file_hash(WRITER / name) == digest, "Changed emission: " + name)
    scores = {}
    hashes = {}
    table = [["Both hidden labels correct", "Groups", "Learned", "Optical counts", "Position"]]
    for split, title in (("dev", "Development"), ("test", "Test")):
        path = REVIEW / (split + ".result.json")
        result = read(path)
        hashes[split] = file_hash(path)
        require(result["freeze_sha256"] == freeze and hashes[split] == recount["cohorts"][split]["result_sha256"],
                "Assessment differs from the native recount")
        for name, digest in result["files"].items():
            require(file_hash(REVIEW / name) == digest, "Changed assessment: " + name)
        scores[split] = result
        table.append([title, str(result["groups"]), *[str(result["arms"][a]["totals"]["both"])
                      for a in ("learned", "optical_count", "position_frequency")]])

    record = dict(file=NAME, table=table, details=[], results=hashes, freeze=freeze,
                  recount=file_hash(REVIEW / "recount.json"), specimens={},
                  archive=scores["test"]["files"]["test.specimens.zip"],
                  layout=dict(width=656, height=328, labels=[],
                              table=dict(x=4, y=27, height=68, columns=[210,92,100,141,105], size=14)),
                  notes="Original masked TEST strips from KLOBIP/OBIMD, CC BY 4.0. Hidden crops are from the "
                        "addressed hand copy. Learned and count predictions use native training exemplars.")
    label(record, "a   Restoring the edition’s ordered pair of sign identities", 4, 0, True)
    cases = {c["id"]: c for c in read(WRITER / "test_emissions.json")["cases"]}
    blobs = []
    with ZipFile(REVIEW / "test.specimens.zip") as selected, ZipFile(DATA / "test.sources.zip") as sources, \
            ZipFile(WRITER / "test_pixels.zip") as outputs:
        for kind, x, heading in (("first_gain", 4, "b   First learned gain"), ("first_loss", 338, "c   First learned loss")):
            spec = scores["test"]["specimens"][kind]
            ident = spec["id"]
            case = cases[ident]
            require(ident == recount["cohorts"]["test"]["original_first_transitions"][kind], "Wrong transition")
            require((spec["reference"] == spec["learned"]) == (kind == "first_gain") and
                    (spec["reference"] == spec["optical_count"]) == (kind == "first_loss"), "Pair identity mismatch")
            record["specimens"][kind] = dict(id=ident, piece=spec["piece"], mask=spec["mask"],
                                             glyph_ids=spec["glyph_ids"], parquet_rows=spec["parquet_rows"])
            label(record, heading, x, 120, True)
            label(record, "Masked line " + spec["piece"], x, 149)
            for key, title, dx, y, scale in (
                ("source", "", 0, 175, .59),
                ("reference", "Hidden pair", 0, 245, .66),
                ("learned", "Learned", 108, 245, .66),
                ("optical_count", "Counts", 214, 245, .66),
            ):
                addr = spec["images"][key]
                data = selected.read(addr["member"])
                require(sha(data) == addr["sha256"], "Specimen PNG changed")
                if key == "source":
                    require(data == sources.read(case["source"] + ".png"), "Input differs from masked original")
                elif key != "reference":
                    require(data == outputs.read(case["arms"][key]["png"] + ".png") and
                            spec[key] == case["arms"][key]["labels"], "Emitted sign identities or pixels differ")
                if title:
                    label(record, title, x + dx, 221)
                add_image(record, blobs, ident, addr["member"], data, x + dx, y, scale)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (18, 83), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
