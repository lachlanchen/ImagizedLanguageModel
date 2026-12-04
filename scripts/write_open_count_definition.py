"""Write an open-spelling definition, sample one, or score a pictured word at one slot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm.masked_count_definition import MAX_WORDS, MODES
from ilm.open_count_canvas import Model


def word_key(text):
    if (
        not isinstance(text, str)
        or not text
        or any(ch not in ink.ALPHABET[1:] for ch in text)
    ):
        raise ValueError("Expected one nonempty printable ASCII word without spaces")
    return native.key(text)


def query(model, source, mode, word, visible, position):
    session = model.session(source)
    if visible is None:
        canvas = [None] * (int(np.argmax(session.lengths())) + 1)
    else:
        cells = json.loads(visible)
        if not isinstance(cells, list) or not 1 <= len(cells) <= MAX_WORDS:
            raise ValueError(
                f"--canvas requires a JSON array with 1 through {MAX_WORDS} slots"
            )
        canvas = [None if cell is None else word_key(cell) for cell in cells]
    if position is None:
        j, law = session.select(canvas, mode)
    else:
        j = position
        law = session.posterior(canvas, j)
    logp = law.log2prob(word)
    return dict(
        position=j,
        canvas_length=len(canvas),
        word=native.spelling(word),
        key=word.hex(),
        probability=2**logp,
        log2_probability=logp,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--mode", choices=MODES, default="infill")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--sample-seed", type=int, help="Draw the length and each word with PCG64"
    )
    action.add_argument("--word", help="Query one surface at a blank slot")
    action.add_argument(
        "--word-png", type=Path, help="Query a single-word native answer strip"
    )
    parser.add_argument(
        "--canvas", help='Partially filled JSON array, e.g. [null,"of",null]'
    )
    parser.add_argument(
        "--position", type=int, help="Zero-based queried slot (default: next reveal)"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="New or empty output directory for generation"
    )
    a = parser.parse_args()
    scoring = a.word is not None or a.word_png is not None
    if not scoring and (a.position is not None or a.canvas is not None):
        parser.error("--position and --canvas apply to word queries")
    if scoring == (a.out_dir is not None):
        parser.error("Use --out-dir for generation and omit it for word queries")
    if (
        a.out_dir is not None
        and a.out_dir.exists()
        and (not a.out_dir.is_dir() or any(a.out_dir.iterdir()))
    ):
        parser.error("Choose an empty or new output directory")
    if a.sample_seed is not None and a.sample_seed < 0:
        parser.error("A PCG64 seed must be nonnegative")
    png = a.page.read_bytes()
    model = Model.load()
    if scoring:
        text = (
            a.word if a.word is not None else ink.read_answer(a.word_png.read_bytes())
        )
        try:
            result = query(model, png, a.mode, word_key(text), a.canvas, a.position)
        except ValueError as error:
            parser.error(str(error))
    else:
        result = (
            model.predict(png, a.mode)
            if a.sample_seed is None
            else model.sample(png, a.mode, a.sample_seed)
        )
        raw = result.pop("png")
        result.update(answer_sha256=sha256(raw).hexdigest(), sample_seed=a.sample_seed)
    result.update(image_sha256=sha256(png).hexdigest(), mode=a.mode)
    encoded = json.dumps(result, ensure_ascii=True, allow_nan=False)
    if not scoring:
        a.out_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.out_dir.parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            (stage / "answer.png").write_bytes(raw)
            (stage / "answer.json").write_text(encoded + "\n")
            stage.rename(a.out_dir)
    print(encoded)


if __name__ == "__main__":
    main()
