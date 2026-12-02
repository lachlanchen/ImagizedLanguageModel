"""Publish all 72 free answers and an editable plate of the first source intervention."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import shutil

from PIL import Image

from ilm.visual_lm.natural_reason import picture, read_runs
from scripts.evaluate_grounded_ink import WORK, EVIDENCE, ARMS
from scripts.evaluate_visual_clause_split import (
    as_png,
    digest,
    file_hash,
    load,
    raster,
    write_json,
)
from scripts.figure_natural_reasons import tighten
from scripts.figure_visual_boundary_origins import render, PAPER
from scripts.fit_grounded_optical_rewrite import member
from scripts.natural_reason_data import word

NAME = "Learning_to_spell_from_a_dictionary_page"
PUBLIC = PAPER / "evidence/grounded_ink_pages.zip"
STRIPS = PAPER / "evidence/grounded_ink_original_strips.zip"
LABELS = ["Passage reader", "Ordinary writer", "Witness-trained writer"]


def strip(raw, start, end):
    words = sum(read_runs(raster(raw)), [])
    if not words:
        return as_png(Image.new("L", (32, 32), 255))
    if not 0 <= start < end <= len(words):
        raise ValueError("Excerpt outside actual answer")
    return tighten(as_png(picture(words[start:end])))


def main():
    scores = load(EVIDENCE / "assessment.json")
    ledger = {r["case"]: r for r in load(WORK / "ledger.json")}
    pages = {r["case"]: r for r in load(WORK / "inputs/pages.json")}
    assert len(ledger) == len(pages) == 24
    series = {
        lab: [scores["counts"][a]["natural"][k] for a in ARMS]
        for k, lab in (("grounded", "Correct origin"), ("complete", "Complete answer"))
    }
    with TemporaryDirectory(prefix="grounded-ink-figure-") as tmp:
        stage = Path(tmp)
        with ZipFile(stage / PUBLIC.name, "w") as z:
            paths = {
                "inputs/question.png": load(EVIDENCE / "inputs.json")["question_sha256"]
            }
            for k, r in pages.items():
                paths[r["member"]] = r["page_sha256"]
                paths.update(
                    {s["png"]: s["sha256"] for s in ledger[k]["arms"].values()}
                )
            assert len(paths) == 97
            for name, sha in sorted(paths.items()):
                blob = (WORK / name).read_bytes()
                assert digest(blob) == sha
                member(z, name, blob)
        details = []
        with ZipFile(stage / STRIPS.name, "w") as stripes, ZipFile(
            stage / PUBLIC.name
        ) as z:

            def crop(name, label, start, end):
                blob = z.read(name)
                data = strip(blob, start, end)
                short = f"{len(details):02d}.png"
                member(stripes, short, data)
                (stage / f"{len(details)}.png").write_bytes(data)
                with Image.open(BytesIO(data)) as image:
                    width, height = image.size
                details.append(
                    dict(
                        original=name,
                        original_sha256=digest(blob),
                        start=start,
                        end=end,
                        label=label,
                        member=short,
                        display_sha256=digest(data),
                        width=width,
                        height=height,
                    )
                )

            for k, label, first in (
                ("00/natural", "Dictionary page", "because"),
                ("00/hypothetical", "Edited page", "possibly"),
            ):
                name = pages[k]["member"]
                words = sum(read_runs(raster(z.read(name))), [])
                start = words.index(word(first))
                crop(name, label, start, len(words))
            for k, arm, label in (
                ("00/natural", "reader", "Reader · original"),
                ("00/natural", "ordinary", "Ordinary · original"),
                ("00/natural", "witnessed", "Witnessed · original"),
                ("00/hypothetical", "witnessed", "Witnessed · edited"),
            ):
                a = ledger[k]["arms"][arm]
                crop(a["png"], label, 0, min(8, sum(a["group_lengths"])))
        dims = render(
            stage,
            details,
            series,
            name=NAME,
            slide=Path(__file__).with_name("grounded_ink_figure.mjs").read_text(),
            categories=LABELS,
            title="Learning to spell from a dictionary page",
            subject="Free writing on original and modified dictionary pages",
        )
        for ext in (".pptx", ".pdf", ".png"):
            shutil.copyfile(stage / (NAME + ext), PAPER / "figures" / (NAME + ext))
        for arch in PUBLIC, STRIPS:
            shutil.copyfile(stage / arch.name, arch)
        write_json(
            EVIDENCE / "figure.json",
            dict(
                file=NAME,
                items=[
                    dict(
                        archive=STRIPS.name,
                        member=d["member"],
                        sha256=d["display_sha256"],
                    )
                    for d in details
                ],
                details=details,
                series=series,
                categories=LABELS,
                dimensions=dims,
                full_archive=file_hash(PUBLIC),
                excerpt_archive=file_hash(STRIPS),
                assessment=file_hash(EVIDENCE / "assessment.json"),
                selection="First natural and edited pages, complete clause from the reason cue, first eight reply words",
                original_png_count=len(paths),
                outputs={
                    ext: file_hash(PAPER / "figures" / (NAME + ext))
                    for ext in (".pptx", ".pdf", ".png")
                },
            ),
        )


if __name__ == "__main__":
    main()
