"""Run the frozen definition writers from one original pictured headword per family."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm import derivative_ink as ink
from ilm.pictured_head_analysis import JointReader
from scripts import prepare_unlisted_head_pages as pages
from scripts.define_from_head import publish
from scripts.etym import affix_definition_data as data
from scripts.etym import unlisted_head_data as cohort

PUBLIC = cohort.PUBLIC.with_name("unlisted_head_writing")
AVAILABILITY = cohort.PUBLIC / "availability.json"
AVAILABLE_SHA = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"
PAGES_SHA = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"
OPTICAL_SHA = "a5dbf90f01b4c82d8f69b7ddade5f338b16d31bc165dfb0a1f28994bc238f162"
ASSESSMENT = cohort.PUBLIC.with_name("unlisted_head_assessment")
SUPPLEMENT = cohort.PUBLIC.with_name("unlisted_head_qwen")
SERVING = cohort.PUBLIC.with_name("derivative_gpu_serving") / "result.json"


def qualified(receipt):
    data.check(receipt["reservation_sha256"] == cohort.RESERVATION_SHA256 and receipt["qualified"],
               "The source cohort did not qualify")
    for split in data.SPLITS:
        rows = [r for r in receipt["cases"] if r["split"] == split]
        usable = sum(r["available"] for r in rows)
        data.check(len(rows) == len({r["group"] for r in rows}) == 24 and
                   usable == receipt["counts"][split]["verified"] and usable >= 16,
                   "Too few independent verified families in " + split)


def timed(operation, *args):
    start = perf_counter()
    value = operation(*args)
    return value, perf_counter() - start


def rendered(text, stop):
    return dict(png=ink.answer(text), text=text, length=len(text.split()), stop=stop)


def recovered_responses(source, reader, masked, editor):
    start = perf_counter()
    analysis = reader.predict(source, "joint")
    images, trace = publish(source, analysis)
    page = images.get("page.png")
    head_seconds = perf_counter() - start
    if page is None:
        blank = rendered("", "abstain")
        elapsed = perf_counter() - start
        arms = {name: dict(blank, status=trace["page_status"]) for name in ("masked", "edit", "base")}
        return arms, trace, page, dict(head_and_page=head_seconds, head_to_masked=elapsed,
                                      masked_writer=None, edit_writer=None)

    prediction, mask_seconds = timed(masked.predict, page)
    elapsed = perf_counter() - start
    edited, edit_seconds = timed(editor.predict, page, "transfer")
    base = rendered(ink.read_source(page)["base_gloss"], "eos")
    arms = dict(masked=prediction, edit=edited, base=base)
    return arms, trace, page, dict(head_and_page=head_seconds, head_to_masked=elapsed,
                                  masked_writer=mask_seconds, edit_writer=edit_seconds)


def emit_case(original, expected, recovered_page, attested_page, reader, masked, editor):
    keys = ("id", "group", "split", "ordinal")
    data.check(all(original[k] == expected[k] for k in keys) and
               data.digest(original["png"]) == original["source"] == expected["head_png"],
               "Changed source, recipient or order")
    data.check(data.digest(attested_page) == expected["attested_page_png"], "Changed supplied page")
    arms, trace, page, timings = recovered_responses(original["png"], reader, masked, editor)
    data.check(page == recovered_page and trace["analysis"] == expected["analysis"] and
               trace["files"].get("page.png") == expected["page_png"] and
               trace["page_status"] == expected["page_status"] and trace["base_sense"] == expected["base_sense"],
               "Head-only route failed to reproduce its frozen evidence")
    arms["attested"], timings["attested_writer"] = timed(masked.predict, attested_page)
    if page == attested_page:
        data.check(arms["masked"] == arms["attested"], "Same pictured page returned different records")
    return {k: expected[k] for k in (*keys, "head_png", "page_png", "attested_page_png")} | dict(
        arms=arms, front_end=trace, seconds=timings)


def freeze(native_sha, qwen_sha, serving_sha):
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    available = data.read(AVAILABILITY, AVAILABLE_SHA)
    qualified(available)
    bound = {cohort.RESERVATION: cohort.RESERVATION_SHA256, AVAILABILITY: AVAILABLE_SHA,
             pages.PUBLIC / "freeze.json": PAGES_SHA, pages.OPTICAL / "freeze.json": OPTICAL_SHA,
             data.NATIVE / "freeze.json": native_sha, data.QWEN / "freeze.json": qwen_sha,
             SERVING: serving_sha, Path(__file__).resolve(): data.sha(Path(__file__))}
    for path, pin in (
        (ASSESSMENT / "selection.json", "c8d5dac2a4deee3d56ffc7fb299e60182557f56d635a5adc87b5ceef85d53760"),
        (ASSESSMENT / "requests.json", "d07dd0b1cce821c52de08e5d8a3ad898d7fdf9ccee4542e76d239ce633808652"),
        (SUPPLEMENT / "requests.json", "a5e1079377156b053b7466b6478c2ad71c48f1b4fd3eaf101a766e03a9446d50"),
        (data.ROOT / "references/unlisted_head_assessment_protocol.md",
         "5a1b38aa26dbb7b7101c6b2d573b44013709994c080871e475b152ebd5835b70"),
    ):
        bound[path] = pin
    data.check(all(data.sha(p) == h for p, h in bound.items()), "Changed prerequisite")
    data.authenticate(native_sha, qwen_sha)
    original_release = data.read(data.NATIVE / "freeze.json", native_sha)
    model_dirs = [data.ROOT / "models" / name for name in ("derivative_mask_writer", "derivational_definition_baseline")]
    for folder in model_dirs:
        fit = folder / "fit.json"
        registered = original_release["bindings"][str(fit.relative_to(data.ROOT))]
        bound[fit] = registered
        for name, h in data.read(fit, registered)["files"].items():
            bound[folder / name] = h
    page_seal = data.validate_release(pages.PUBLIC, PAGES_SHA, {"pages.jsonl.gz", "pixels.zip"},
                                      {cohort.RESERVATION: cohort.RESERVATION_SHA256})
    data.validate_release(pages.OPTICAL, OPTICAL_SHA, {"analyses.jsonl.gz"}, {pages.FIT: pages.FIT_SHA})
    source_rows = [r for s in data.SPLITS for r in cohort.inputs(s)]
    enrolled = list(data.records(pages.PUBLIC / "pages.jsonl.gz", page_seal["files"]["pages.jsonl.gz"]))
    data.check(all(a["id"] == b["id"] for a, b in zip(enrolled, available["cases"], strict=True)),
               "Availability roster changed")
    import torch
    from ilm.derivative_mask_writer import Writer
    from ilm.derivational_definition_baseline import Baseline
    from scripts.freeze_visual_derivative import register_output

    torch.set_num_threads(1)
    reader, optical_load = timed(JointReader.load, pages.FIT.parent)
    masked, mask_load = timed(Writer.load, model_dirs[0])
    editor, edit_load = timed(Baseline.load, model_dirs[1])
    known = {answer for r in data.train() for answer in r["definitions"]}
    bound[data.ROOT / "scripts/freeze_visual_derivative.py"] = original_release["bindings"]["scripts/freeze_visual_derivative.py"]
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp, ZipFile(pages.PUBLIC / "pixels.zip") as inputs:
        stage = Path(tmp) / "release"
        stage.mkdir()
        rows = []
        seen = set()
        with ZipFile(stage / "pixels.zip", "w") as answers:
            def put(raw):
                h = data.digest(raw)
                if h not in seen:
                    answers.writestr(h + ".png", raw)
                    seen.add(h)
                return h
            for src, expected in zip(source_rows, enrolled, strict=True):
                h = expected["page_png"]
                expected_page = inputs.read(h + ".png") if h is not None else None
                attested = inputs.read(expected["attested_page_png"] + ".png")
                row = emit_case(src, expected, expected_page, attested, reader, masked, editor)
                row["arms"] = {k: register_output(v, put, known) for k, v in row["arms"].items()}
                rows.append(row)
        with ZipFile(stage / "pixels.zip") as archived:
            for h in seen:
                data.check(data.digest(archived.read(h + ".png")) == h, "Changed archived answer")
        return pages.finish(stage, PUBLIC, "emissions.jsonl.gz", rows, bound,
                            restore_seconds=dict(reader=optical_load, masked=mask_load, editor=edit_load),
                            counts=page_seal["counts"], answer_images=len(seen), torch_threads=torch.get_num_threads())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native", "qwen", "serving"):
        parser.add_argument("--" + flag + "-sha", required=True)
    args = parser.parse_args()
    print(freeze(args.native_sha, args.qwen_sha, args.serving_sha), flush=True)
