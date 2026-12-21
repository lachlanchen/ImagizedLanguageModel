"""Preserve a previous edition with only the files LaTeX actually used."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import argparse
import datetime as dt
import json
import shutil
import subprocess
import fitz

HERE = Path(__file__).resolve().parent
ARTICLE = "manuscript.tex"
AUDITS = (
    "glyph_stream_article.json",
    "stream_figures.json",
    "visual_output_figure_index.json",
)


def check(condition, name):
    if not condition:
        raise ValueError(name)


def build(source, output):
    log = output / "typesetting.log"
    with log.open("wb") as stream:
        process = subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-recorder",
                "-halt-on-error",
                "-interaction=nonstopmode",
                "-outdir=" + str(output),
                ARTICLE,
            ],
            cwd=source,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise ValueError(log.read_text(errors="ignore")[-1300:])
    return output / "manuscript.pdf"


def inputs(source, work):
    files = set()
    for line in (work / "manuscript.fls").read_text().splitlines():
        if not line.startswith("INPUT "):
            continue
        f = (source / line[6:]).resolve()
        if f.is_relative_to(source):
            check(
                f.suffix
                in {
                    ".tex",
                    ".sty",
                    ".cls",
                    ".pdf",
                    ".jpg",
                    ".png",
                    ".jpeg",
                    ".bbl",
                    ".bib",
                },
                f,
            )
            files.add(f.relative_to(source))
    check(Path(ARTICLE) in files, "Main source missing from recorder")
    return sorted(files)


def compare(expected, reproduced):
    with fitz.open(expected) as a, fitz.open(reproduced) as b:
        check(len(a) == len(b), "Page count differs")
        for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
            check(
                x.rect == y.rect and x.get_pixmap().samples == y.get_pixmap().samples,
                f"Changed page {i}",
            )
        return len(a)


def run():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE).decode().strip()

    revision = git("log", "-1", "--format=%H", "--", "manuscript.pdf")
    stamp = git("log", "-1", "--format=%cs", revision)
    day = dt.date.fromisoformat(stamp)
    final = HERE / "versions" / (stamp + "-" + revision[:8])
    check(not final.exists(), "Already archived")
    public = HERE / "manuscript.pdf"
    report = json.loads((HERE / "evidence" / AUDITS[0]).read_bytes())
    check(
        sha256(public.read_bytes()).hexdigest() == report["ink"],
        "Current manuscript digest",
    )
    check(
        public.read_bytes() == (HERE / "visual_language_paper.pdf").read_bytes(),
        "PDF aliases",
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = root / "edition"
        pack.mkdir()
        initial = build(HERE, root)
        files = inputs(HERE, root)
        check(
            not git(
                "diff",
                "--name-only",
                revision,
                "--",
                "manuscript.pdf",
                *(str(f) for f in files),
                *("evidence/" + f for f in AUDITS),
            ),
            "Changed input",
        )
        git("ls-files", "--error-unmatch", "--", *(str(f) for f in files))
        with ZipFile(
            pack / "source.zip", "w", compression=ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for f in files:
                info = ZipInfo(f.as_posix(), (day.year, day.month, day.day, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                archive.writestr(
                    info,
                    (HERE / f).read_bytes(),
                    compress_type=ZIP_DEFLATED,
                    compresslevel=6,
                )
        source = root / "source"
        work = root / "repeat"
        work.mkdir()
        with ZipFile(pack / "source.zip") as archive:
            archive.extractall(source)
        recovered = build(source, work)
        check(files == inputs(source, work), "Incomplete archive")
        check(compare(public, initial) == report["pages"], "Reading page count")
        pages = compare(public, recovered)
        shutil.copyfile(public, pack / "reading.pdf")
        for f in AUDITS:
            shutil.copyfile(HERE / "evidence" / f, pack / f)
        result = dict(
            commit=revision,
            pages=pages,
            inputs=len(files),
            render_dpi=72,
            different_pages=[],
            renderer="PyMuPDF " + fitz.VersionBind,
            files={
                f.name: sha256(f.read_bytes()).hexdigest()
                for f in sorted(pack.iterdir())
            },
        )
        print(final.name, len(files), pages, result["files"]["reading.pdf"])
        (pack / "reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
        shutil.copytree(pack, final)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
