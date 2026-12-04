"""Fixtures for authentic crop addressing, split closure and the two-cell mask."""

from io import BytesIO

from PIL import Image
import pytest

from scripts.etym import obimd_gap_data as d
from scripts.etym import prepare_obimd_gap_data as build


def test_packed_orientation_white_missing_and_hidden_invariance():
    stroke = bytes([0x80]) + bytes(511)
    last = bytes(511) + bytes([1])
    cells = (None, stroke, last, stroke, last, None)
    raw = d.pixels(cells, 2)
    assert raw == d.pixels((None, stroke, None, None, last, None), 2)
    assert d.decode(raw) == ((None, stroke, None, None, last, None), 2)
    with Image.open(BytesIO(raw)) as im:
        assert im.size == (384, 64) and im.mode == "L"
        assert im.getpixel((64, 0)) == 0 and im.getpixel((65, 0)) == 255
        assert im.getpixel((319, 63)) == 0 and im.getpixel((318, 63)) == 255
        assert im.crop((128, 0, 256, 64)).getextrema() == (127, 127)
        im.putpixel((128, 0), 0)
        corrupt = BytesIO()
        im.save(corrupt, format="PNG")
    with pytest.raises(ValueError):
        d.decode(corrupt.getvalue())
    with Image.open(BytesIO(d.reply((stroke, last)))) as im:
        assert im.getpixel((0, 0)) == im.getpixel((127, 63)) == 0


def test_address_ambiguity_opaque_labels_and_flanks():
    spec = dict(glyph_id="abc", label="s", char=None)
    row = ("p", "InscriptionSentence", "s", None, "ink", 1)
    assert build.joins(spec, *row[:2], {"abc": [row, row]}) == (
        "ink",
        1,
        "repeated_identical",
    )
    assert build.joins(spec, *row[:2], {"abc": [row, (*row[:4], "other", 2)]}) == (
        None,
        None,
        "ambiguous_address",
    )
    assert build.joins(dict(spec, char="x"), *row[:2], {"abc": [row]}) == (
        None,
        None,
        "unmatched_address",
    )
    labels = tuple(map(build.label, ("unknown", "x", "y", "□", "z", "z")))
    assert labels == (None, "x", "y", None, "z", "z")
    assert build.starts(labels, (1,) * 6) == [1]
    assert build.starts(labels, (None, 1, 1, 1, 1, 1)) == []


def test_partition_by_whole_substantial_line_image_and_mask_only():
    def group(piece, seq, ink):
        return {
            "piece": piece,
            "labels": tuple(seq),
            "cells": tuple(ink),
            "mask_start": 2,
        }

    a = group("z", "abbabc", list("abcdef"))
    b = group("y", "abbabc", list("ghijkl"))
    c = group("w", "aadddd", list("ghZZkl"))
    partial = group("u", "abbabx", list("mnopqr"))
    repeated = [
        group("m", "xxxxxx", list("stuvwx")),
        group("n", "xxxxxx", list("123456")),
    ]
    rows = [a, b, c, partial, *repeated]
    build.partition(rows)
    assert [r["component"] for r in rows] == ["w", "w", "w", "u", "m", "n"]
    build.partition(list(reversed(rows)))
    assert [r["component"] for r in rows] == ["w", "w", "w", "u", "m", "n"]


def test_reference_hash_and_cohort_required(tmp_path):
    seal = tmp_path / "freeze.json"
    seal.write_text('{"files":{}}')
    with pytest.raises(ValueError, match="Wrong external"):
        next(d.references("dev", freeze_path=seal, freeze_sha256="0" * 64))
    with pytest.raises(ValueError, match="bind the cohort"):
        next(d.references("test", freeze_path=seal, freeze_sha256=d.file_hash(seal)))
