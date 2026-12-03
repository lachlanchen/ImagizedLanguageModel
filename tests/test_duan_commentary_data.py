from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from ilm.visual_lm import duan_page as codec
from scripts.etym import prepare_duan_commentary as data


def roundtrip(image):
    with BytesIO() as buf:
        image.save(buf, format="PNG")
        buf.seek(0)
        with Image.open(buf) as actual:
            return actual.copy()


def test_native_wrapping_rules_and_byte_exact_reply():
    raw = [bytes([0, intensity]) * 512 for intensity in (41, 217)]
    palette = {codec.tile_key(tile): tile for tile in raw}
    a, b = palette
    clauses = [(a,), tuple([b, a] * 48)]
    im = roundtrip(codec.pack_page(clauses, palette))
    assert im.size == (32 * 32, 5 * 32)
    assert codec.read_page(im) == (clauses, palette)
    assert codec.read_reply(roundtrip(codec.reply_from_page(im, 1))) == (
        clauses[1],
        palette,
    )
    note = (a, b) * 128
    assert codec.read_note(roundtrip(codec.pack_note(note, palette))) == (note, palette)
    with pytest.raises(ValueError):
        codec.pack_page([clauses[1] + (b,)], palette)
    with pytest.raises(IndexError):
        codec.reply_from_page(im, -1)
    with pytest.raises(ValueError):
        codec.pack_note((a,), {a: raw[1]})
    arr = np.array(im)
    arr[64:96, 32:64] = 255
    with pytest.raises(ValueError, match="contiguous"):
        codec.read_page(Image.fromarray(arr))


def test_raw_ambiguity_boundaries_and_protected_demo():
    codes = dict(A=0, B=1, X=2, Y=3, Q=4, Z=5, T=6)
    pairs = [
        ("A", "X"),
        ("B", "Q"),
        ("A", "Y"),
        ("A", "Q"),
        ("B", "Z"),
        ("B", "T"),
        ("A", "?" * 260),
    ]
    r = dict(id="duan/3", char="example", raw_row=0, split="train", pairs=pairs)
    counts = Counter()
    result, error = data.screen(r, codes, {"X"}, {(codes["T"],)}, counts)
    assert error is None and result["clauses"] == [(0,), (1,)]
    assert [(n["ordinal"], n["target"]) for n in result["notes"]] == [(2, 0), (4, 1)]
    assert counts["links_ambiguous_within_page"] == 2
    assert (
        counts["links_exact_text_in_other_split"]
        == counts["links_exact_ink_in_other_split"]
        == 1
    )
    assert counts["links_overlong_note"] == 1
    assert (
        data.screen(
            dict(r, pairs=pairs + [("?", "X")]), codes, set(), set(), Counter()
        )[1]
        == "unsupported_clause"
    )
    demo = dict(r, split="demo", char="言")
    kept, _ = data.screen(demo, codes, {"X"}, set(), Counter())
    assert kept["notes"][0]["ordinal"] == 0
    assert data.split_of("言") == "demo"
    assert data.cross_masks([demo, r], codes)[0] >= {"X", "Y", "Z"}
