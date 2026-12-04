"""Write a pictured English definition using the sparse ordered count decoder."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm.definition_count_sparse import SparseModel
from ilm.pictured_head_analysis import JointReader
from scripts.etym.affix_definition_data import digest
from scripts.full_definition_count import FULL, emit
from scripts.train_definition_count import FIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=("internal", "full"), default="full")
    parser.add_argument("--head-only", action="store_true",
                        help="Build the page from one canonical headword and its inferred base")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error("Choose an empty or new output directory")
    raw = args.image.read_bytes()
    model = SparseModel.load(FIT if args.model == "internal" else FULL, "ordered")
    reader = JointReader.load() if args.head_only else None
    page, answer, cost = emit(model, raw, reader)
    pixels = answer.pop("png")
    result = dict(**answer, model=args.model, **cost, input_sha256=digest(raw),
                  page_sha256=digest(page) if page else None, answer_sha256=digest(pixels))
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "answer"
        stage.mkdir()
        if page is not None:
            (stage / "page.png").write_bytes(page)
        (stage / "answer.png").write_bytes(pixels)
        (stage / "answer.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(args.out_dir)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
