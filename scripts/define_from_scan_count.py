"""Write a definition from a tightly cropped printed headword on CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from ilm import derivative_ink as ink
from ilm.definition_count_sparse import SparseModel
from ilm.printed_derivative import Reader
from scripts.define_from_scan import analyze
from scripts.etym.affix_definition_data import digest
from scripts.full_definition_count import FULL


def define(raw, reader, writer=None):
    """Return generated PNGs and the trace. The supplied scan stays with the caller."""
    scans, trace = analyze(reader, raw, mode="greedy")
    page = scans.get("page.png")
    status = trace["page_status"]
    images = {"head.png": scans["head.png"]}
    if page and all(ink.read_source(page).values()):
        images["page.png"] = page
        if writer is None:
            writer = SparseModel.load(FULL, "ordered")
        answer = writer.predict(page)
        status = "returned"
    else:
        if status == "ok":
            status = "empty_page"
        answer = dict(text="", length=0, stop="abstain", png=ink.answer(""))
    images["answer.png"] = answer.pop("png")
    record = dict(
        **answer,
        status=status,
        input_sha256=digest(raw),
        analysis=trace["analysis"],
        base_sense=trace["base_sense"],
        page_status=trace["page_status"] if status != "empty_page" else status,
        scan_mode="greedy",
        writer="full_sparse_ordered",
        files={name: digest(blob) for name, blob in images.items()},
    )
    return images, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image", type=Path, help="One tightly cropped, single printed word"
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="New or empty directory for the generated images and JSON",
    )
    args = parser.parse_args()
    if args.out_dir.exists() and (
        not args.out_dir.is_dir() or any(args.out_dir.iterdir())
    ):
        parser.error("Choose a new or empty output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    images, result = define(args.image.read_bytes(), Reader.load())
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for name, blob in images.items():
            (stage / name).write_bytes(blob)
        (stage / "answer.json").write_text(output, encoding="utf8")
        stage.rename(args.out_dir)
    print(output, end="")


if __name__ == "__main__":
    main()
