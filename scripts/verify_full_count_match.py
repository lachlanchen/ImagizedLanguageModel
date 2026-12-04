"""Reconstruct both matched count-writer source rosters without derivative references."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import affix_definition_data as old
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    file_sha,
    read_rows,
    source_bytes,
)
from scripts.score_derivative_heads import verified
from scripts.score_visual_derivative import verified_archive

EVID = Path("references/evidence")
FULL = EVID / "full_definition_count"
OUT = EVID / "count_writer_matched_assessment"
TASKS = ("four_field", "unlisted")
PANEL = EVID / "visual_derivative_assessment/reservation.json"
HEAD = EVID / "unlisted_head_cohort/reservation.json"
PAGES = EVID / "unlisted_head_pages"
PROTOCOL = Path("references/count_writer_matched_assessment_protocol.md")
REG = "42044cd769102184656e4d1f5ad341cfd7434aec92e730fdd925e4e01295908f"
PANEL_SHA = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
HEAD_SHA = "ed76fb324ec96ca39a13579910b2184497ca6177ab200a872677ae9425e7be53"
PAGES_SHA = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"


def verify_full(pin):
    seal = verified(FULL / "freeze.json", pin)
    require(
        seal["bindings"].get(str(PROTOCOL)) == REG
        and file_sha(PANEL) == PANEL_SHA
        and file_sha(HEAD) == HEAD_SHA,
        "Source reservation changed",
    )
    verified(PAGES / "freeze.json", PAGES_SHA)
    fullfit = Path("models/full_definition_count/fit.json")
    require(str(fullfit) in seal["bindings"], "Missing full fit")
    fit = verified(fullfit, seal["bindings"][str(fullfit)])
    require(
        (fit["source_rows"], fit["senses"]) == (7754, 13019),
        "Different training release",
    )
    four = read(PANEL)["cases"]
    original = {r["id"]: r for s in SPLITS for r in old.inputs(s)}
    heads = read(HEAD)["cases"]
    pages = {r["id"]: r for r in read_rows(PAGES / "pages.jsonl.gz")}
    cost = read(FULL / "cost.json")
    timing = {(r["task"], r["id"]): r for r in cost["cases"]}
    require(len(timing) == len(cost["cases"]) == 96, "Incomplete or duplicate costs")
    summary = {}
    with ZipFile(HEAD.parent / "sources.zip") as hi, ZipFile(
        PAGES / "pixels.zip"
    ) as pi:
        for task in TASKS:
            inputs = [
                r
                for s in SPLITS
                for r in (
                    four[s]
                    if task == "four_field"
                    else [h for h in heads if h["split"] == s]
                )
            ]
            rows = read_rows(FULL / (task + ".emissions.jsonl.gz"))
            images = verified_archive(FULL / (task + ".pixels.zip"))
            require(
                len(rows) == 48 and len({r["id"] for r in rows}) == 48,
                "Incomplete task",
            )
            accounted = set()
            for expected, row in zip(inputs, rows, strict=True):
                require(
                    all(
                        expected[k] == row[k]
                        for k in ("id", "group", "split", "ordinal", "source")
                    ),
                    "Panel or source mismatch",
                )
                if task == "four_field":
                    raw = source_bytes(original[row["id"]])
                    page = row["source"]
                else:
                    raw = hi.read(expected["member"])
                    page = pages[row["id"]]["page_png"]
                    if page:
                        require(
                            images[page] == pi.read(page + ".png"),
                            "Recovered page differs",
                        )
                require(
                    row["input_page"] == page and images[row["source"]] == raw,
                    "Incorrect native input",
                )
                arm = row["arms"]["count"]
                require(
                    arm["length"] == len(arm["text"].split())
                    and images[arm["png"]] == ink.answer(arm["text"])
                    and ink.read_answer(images[arm["png"]]) == arm["text"],
                    "Changed complete answer",
                )
                require(
                    (page is None) == (arm["stop"] == "abstain")
                    and (page is not None or not arm["text"]),
                    "Incorrect empty-page fallback",
                )
                t = timing[task, row["id"]]
                require(
                    all(
                        row[k] == t[k]
                        for k in ("seconds", "cpu_seconds", "head_and_page_seconds")
                    ),
                    "Latency differs from sealed cost",
                )
                accounted.update([row["source"], arm["png"]])
                if page:
                    accounted.add(page)
            require(accounted == set(images), "Unexpected image inventory")
            summary[task] = dict(
                rows=len(rows),
                missing_pages=sum(r["input_page"] is None for r in rows),
                cost_seconds=sum(r["seconds"] for r in rows),
            )
    receipt = dict(
        full=pin,
        protocol=REG,
        panel=PANEL_SHA,
        heads=HEAD_SHA,
        pages=PAGES_SHA,
        fit=seal["bindings"][str(fullfit)],
        cost=file_sha(FULL / "cost.json"),
        tasks=summary,
        scorer=file_sha(Path(__file__)),
    )
    save(OUT / "native_check.json", encode(receipt))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full_sha256")
    verify_full(p.parse_args().full_sha256)
    print(file_sha(OUT / "native_check.json"))
