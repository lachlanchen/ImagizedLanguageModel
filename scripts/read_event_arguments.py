"""Locate a pictured predicate's overt arguments and return their original ink."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ilm.visual_lm.natural_reason import picture, read_runs, row_picture

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "models/optical_event_arguments/ink.pkl"
ROLES = ("actor", "undergoer")


def clauses(page):
    groups = []
    current = []
    for line in read_runs(page):
        if line:
            current.extend(line)
        elif current:
            groups.append(tuple(current))
            current = []
    if current:
        groups.append(tuple(current))
    return groups


def posterior(reader, words, predicate):
    if not 0 <= predicate < len(words):
        raise ValueError("The marked word lies outside the selected clause")
    probabilities = tuple(
        np.asarray(v, dtype=np.float64) for v in reader.predict(words, predicate)
    )
    if len(probabilities) != len(ROLES):
        raise ValueError("Expected one distribution per argument")
    for p in probabilities:
        if (
            p.shape != (len(words) + 1,)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.isclose(p.sum(), 1, atol=1e-6)
        ):
            raise ValueError("Invalid optical argument distribution")
    return probabilities


def role_image(words, index):
    return row_picture([[]]) if index == len(words) else picture([words[index]])


def ink_png(image):
    output = BytesIO()
    image.save(output, format="PNG", compress_level=3)
    return output.getvalue()


def read_page(reader, image, clause, predicate):
    groups = clauses(image)
    if not 0 <= clause < len(groups):
        raise ValueError("The requested clause is absent")
    words = groups[clause]
    probs = posterior(reader, words, predicate)
    details = dict(clause=clause, predicate=predicate, words=len(words), roles={})
    images = {}
    for role, p in zip(ROLES, probs, strict=True):
        index = int(p.argmax())
        images[role] = role_image(words, index)
        details["roles"][role] = dict(
            word=index if index < len(words) else None,
            probability=float(p[index]),
            probabilities=p.tolist(),
        )
    return images, details


def main():
    from ilm.visual_lm.event_arguments import ArgumentReader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--predicate",
        type=int,
        required=True,
        help="Zero-based pictured word in the selected clause",
    )
    parser.add_argument(
        "--clause", type=int, default=0, help="Zero-based group separated by blank rows"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.output_directory.exists():
        raise FileExistsError(args.output_directory)
    with Image.open(args.page) as image:
        images, details = read_page(
            ArgumentReader.load(args.model), image, args.clause, args.predicate
        )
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
