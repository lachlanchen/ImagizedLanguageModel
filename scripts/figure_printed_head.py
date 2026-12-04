"""Compare recorded morphological analyses with the public printed-head reader's outputs."""
from argparse import ArgumentParser

from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_tla_word_reading import ledger
from scripts.figure_visual_usage import label
from scripts.figure_word_derivation import read, require, sha


EVIDENCE = ROOT / "references/evidence"
ASSESSMENT = EVIDENCE / "printed_head_assessment"
EXAMPLES = EVIDENCE / "printed_head_cli_specimens"
RECEIPT = ROOT / "publication/ilm-nature/evidence/printed_head_figure.json"
NAME = "Reading_a_headword_in_proportional_print"


def material():
    score = read(ASSESSMENT / "result.json")
    outputs = read(EXAMPLES / "receipt.json")
    recount = read(ASSESSMENT / "recount.json")
    score_hash = file_hash(ASSESSMENT / "result.json")
    require(outputs["assessment_sha256"] == recount["result_sha256"] == score_hash, "Score binding differs")
    require(outputs["native_sha256"] == score["native"], "Native release differs")
    require(file_hash(ASSESSMENT / "rows.jsonl.gz") == score["files"]["rows.jsonl.gz"], "Score ledger differs")
    rows = ledger(ASSESSMENT / "rows.jsonl.gz")
    private = {r["source"] for r in rows} | {r["normalized_sha256"] for r in rows}
    examples = {(r["split"], r["selection"]): r for r in outputs["cases"]}
    rec = dict(file=NAME, score=score_hash, specimens=file_hash(EXAMPLES / "receipt.json"),
               details=[], cases=[], table=[["Split", "Requests", "Families", "Head exact", "All three", "Literal rule"]],
               layout=dict(width=656, height=417, labels=[],
                           table=dict(x=4, y=27, height=81, columns=[87,110,103,122,111,115], size=14)),
               notes="Source locators refer to the privately consulted volumes. All pictures are complete public "
                     "CLI answer strips. 'Recorded pair' gives the Wiktionary analysis through Kaikki. "
                     "The final two rows are the first development gain against stripping and the only optical error.")
    blobs = []
    label(rec, "a   Reading whole spellings absent from optical training", 4, 0, True)
    label(rec, "b   First complete success and failure in each split", 4, 125, True)
    label(rec, "c   A recovered spelling change and an optical error", 4, 302, True)
    for y in (154, 332):
        for x, title in ((4, "Source page"), (147, "Returned head"), (292, "Base"), (423, "Affix"), (504, "Recorded pair")):
            label(rec, title, x, y)

    for split in ("dev", "test"):
        subset = sorted((r for r in rows if r["split"] == split and r["priority"] and not r["seen"]),
                        key=lambda r: r["ordinal"])
        counts = [len(subset), len({r["group"] for r in subset}),
                  sum(r["arms"]["pooled"]["head_hit"] for r in subset),
                  sum(r["arms"]["pooled"]["all_hit"] for r in subset)]
        independent = recount["priority_optically_unseen"][split]
        require(counts == [independent["pooled"][i] for i in (0, 1, 2, 4)], "Subset counts differ")
        literal = sum(r["arms"]["literal"]["all_hit"] for r in subset)
        require(literal == independent["literal"][4], "Literal control differs")
        rec["table"].append([split.upper(), *map(str, counts), str(literal)])
        first_correct = next(r for r in subset if r["arms"]["pooled"]["all_hit"])
        first_failure = next(r for r in subset if not r["arms"]["pooled"]["all_hit"])
        first_y = 181 if split == "dev" else 242
        selected = [("first_correct", first_correct, first_y), ("first_failure", first_failure, first_y + 30)]
        if split == "dev":
            gain = next(r for r in subset if r["arms"]["pooled"]["all_hit"] and not r["arms"]["literal"]["all_hit"])
            selected.append(("first_gain_vs_literal", gain, 359))
        else:
            error, = [r for r in subset if not r["arms"]["pooled"]["head_hit"]]
            selected.append(("first_spelling_error", error, 389))

        for selection, r, y in selected:
            case = examples[split, selection]
            require((case["id"], case["source"], case["book"], case["page"]) ==
                    (r["id"], r["source"], r["book"], r["location"]["page"]), "Selected case differs")
            prefix = split + "/" + selection + "/"
            trace_path = EXAMPLES / prefix / "analysis.json"
            require(file_hash(trace_path) == case["files"][prefix + "analysis.json"], "Trace differs")
            trace = read(trace_path)
            require(trace["input_sha256"] == case["source"] and trace["analysis"] == case["returned"], "CLI replay differs")
            book = {"ayto": "Ayto", "jin-root": "Jin root"}[r["book"]]
            label(rec, f"{split.upper()} · {book} {case['page']}", 4, y + 3)
            label(rec, r["base"] + ", " + r["affix"], 504, y + 3)
            for field, x in (("head", 147), ("base", 292), ("affix", 423)):
                returned = case["returned"][field]
                require(returned == r["arms"]["pooled"][field] and case["expected"][field] == r[field], "Field differs")
                name = field + ".png"
                if returned is None:
                    require(name not in trace["files"], "Unexpected output for abstention")
                    if field == "base":
                        label(rec, "Abstained", x, y + 3)
                    continue
                member = prefix + name
                data = (EXAMPLES / member).read_bytes()
                require(sha(data) == trace["files"][name] == case["files"][member] and sha(data) not in private,
                        "CLI output binding differs")
                place_png(rec["details"], blobs, r["id"], field, member, data, x, y, .87)
            rec["cases"].append(dict(split=split, selection=selection, id=r["id"], source=r["source"],
                                     book=book, page=case["page"], expected=case["expected"]))
    return rec, blobs


def publish(build=False):
    record, blobs = material()
    return publish_plate(record, blobs, RECEIPT, (20, 89), build)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    publish(not parser.parse_args().verify)
