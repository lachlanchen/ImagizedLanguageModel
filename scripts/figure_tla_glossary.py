"""Bind paired German responses and full pictured Egyptian sentences to Figure 8."""

from argparse import ArgumentParser
from zipfile import ZipFile

from scripts.figure_clause_splice_language import EV
from scripts.figure_duan_visible_glyph import publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_visual_usage import add_image, label
from scripts.figure_word_derivation import read, require, sha

EVROOT = ROOT / "references/evidence"
REVIEW = EVROOT / "tla_glossary_assessment"
SUPPLEMENT = EVROOT / "tla_cue_only_assessment"
WRITER = EVROOT / "tla_glossary_translation"
RELAY = EVROOT / "tla_glossary_relay"
NAME = "Writing_German_from_Egyptian_dictionary_cues"
RECEIPT = EV / "tla_glossary_figure.json"


def material():
    score = read(REVIEW / "result.json")
    supplement = read(SUPPLEMENT / "result.json")
    for folder, result in ((REVIEW, score), (SUPPLEMENT, supplement)):
        for member, digest in result["files"].items():
            require(file_hash(folder / member) == digest, "Assessment file differs: " + member)
    table = [["Credits per 16 sources", "Context", "Focal", "Exchanged", "No cues", "Retrieval"]]
    arms = ("context", "focal", "exchanged", "none", "nearest")
    for split, title in (("dev", "Development"), ("test", "Test")):
        first = score["reviewers"]["primary"][split]["arms"]
        second = score["reviewers"]["secondary"][split]["arms"]
        require(all(first[a]["n"]==16 and first[a]["stopped_whole"]==second[a]["stopped_whole"]
                    for a in arms), "Whole counts differ")
        table.append([title + " • whole", *[str(first[a]["stopped_whole"]) for a in arms]])
        table.append([title + " • at least partial", *[f"{first[a]['partial_or_whole']} / {second[a]['partial_or_whole']}"
                                                     for a in arms]])
    record = dict(file=NAME, score=file_hash(REVIEW / "result.json"),
                  supplement=file_hash(SUPPLEMENT / "result.json"), archive=score["files"]["specimens.zip"],
                  relay_archive=supplement["files"]["specimens.zip"], details=[], specimens={}, table=table,
                  layout=dict(width=656, height=433, labels=[],
                              table=dict(x=4,y=25,height=103,columns=[209,82,75,104,87,91],size=13)),
                  notes="Original Egyptian source strips and complete returned German text as rendered for "
                        "assessment. TLA, BBAW and SAW, CC BY-SA 4.0. Partial counts give readers A / B.")
    label(record, "a   Could the German reply convey the whole Egyptian proposition?", 4, 0, True)
    blobs = []
    selected = read(REVIEW / "specimens.json")
    for split, heading, top in (("dev","b   Development inventory • first contextual partial",154),
                                ("test","c   Test description of a reddened face • first contextual partial",287)):
        case = selected[split]["first_partial"]
        ident = case["id"]
        require(selected[split]["first_gain"] is None and selected[split]["first_loss"] is None,
                "A whole gain or loss against focal cues exists")
        prefix = "" if split=="dev" else "test_"
        parent = next(r for r in read(WRITER / (prefix+"emissions.json"))["cases"] if r["id"]==ident)
        dev = split=="dev"
        if dev:
            require(supplement["splits"]["dev"]["first"]["first_gain"] == ident, "Relay first gain differs")
        label(record, heading, 4, top, True)
        record["specimens"][split] = dict(id=ident, reference=case["references"], outputs={})
        with ZipFile(REVIEW / "specimens.zip") as primary, ZipFile(SUPPLEMENT / "specimens.zip") as extra, \
             ZipFile(EVROOT / "tla_glossary_translation_data" / (split+".sources.zip")) as inputs:
            member=case["files"]["source"]
            data=primary.read(member)
            require(sha(data)==parent["source_png"] and data==inputs.read(sha(data)+".png"), "Source differs")
            if dev:
                require(data==extra.read("dev/first_gain/source.png"), "Relay recipient differs")
            add_image(record,blobs,ident,member,data,4,top+25,.46,43)
            y=top+(51 if dev else 61)
            for arm, subtitle, x in (("context","Image and contextual cues",4),
                                    ("relay" if dev else "focal",
                                     "Same cues, image removed" if dev else "Image and focal cues",333)):
                if arm=="relay":
                    folder=RELAY
                    relay=next(r for r in read(folder/"emissions.json")["cases"] if r["id"]==ident)
                    answer=relay["arms"][arm]
                    member="dev/first_gain/relay.png"
                    data=extra.read(member)
                else:
                    folder=WRITER
                    answer=parent["arms"][arm]
                    member=case["files"][arm]
                    data=primary.read(member)
                    if dev:
                        require(data==extra.read("dev/first_gain/full.png"), "Regraded reply differs")
                with ZipFile(folder/(prefix+"pixels.zip")) as pixels, ZipFile(folder/"raw.zip") as raw:
                    require(data==pixels.read(answer["png"]+".png") and sha(data)==answer["png"],
                            "Assessed PNG differs from emission")
                    original=raw.read(answer["utf8_member"])
                    require(sha(original)==answer["utf8_sha256"] and original.decode()==answer["text"],
                            "Returned text differs")
                record["specimens"][split]["outputs"][arm]=dict(png=sha(data),text_sha256=sha(original),
                                                                utf8_member=answer["utf8_member"],stop=answer["stop"])
                label(record,subtitle,x,y)
                add_image(record,blobs,ident,member,data,x,y+20,.45)
    return record, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (15,105), build)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    publish(not parser.parse_args().verify)
