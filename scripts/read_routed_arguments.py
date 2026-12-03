"""Read a marked predicate's pictured arguments with a learned subject router."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ilm.visual_lm.event_arguments import ArgumentReader
from ilm.visual_lm.routed_event_reader import RoutedArgumentReader
from ilm.visual_lm.subject_route import SubjectRouter
from scripts.read_event_arguments import DEFAULT, ROOT, ink_png, read_page

DEFAULT_ROUTER = ROOT / "models/subject_route/ink.pkl"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--predicate", required=True, type=int, help="Zero-based word in the clause"
    )
    parser.add_argument(
        "--clause", default=0, type=int, help="Zero-based clause on the page"
    )
    parser.add_argument(
        "--base", "--model", default=DEFAULT, type=Path, help="Frozen argument reader"
    )
    parser.add_argument(
        "--router", default=DEFAULT_ROUTER, type=Path, help="Subject router"
    )
    args = parser.parse_args(argv)
    if args.output_directory.exists():
        raise FileExistsError(args.output_directory)
    reader = RoutedArgumentReader(
        ArgumentReader.load(args.base), SubjectRouter.load(args.router)
    )
    with Image.open(args.page) as page:
        images, details = read_page(reader, page, args.clause, args.predicate)
    args.output_directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_directory.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for role, image in images.items():
            (stage / f"{role}.png").write_bytes(ink_png(image))
        (stage / "reading.json").write_text(
            json.dumps(details, indent=2, allow_nan=False) + "\n"
        )
        stage.rename(args.output_directory)
    print(args.output_directory / "reading.json")


if __name__ == "__main__":
    main()
