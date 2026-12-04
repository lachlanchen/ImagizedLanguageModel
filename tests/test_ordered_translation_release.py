from io import BytesIO
import json
from hashlib import sha256
import sqlite3
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scripts.freeze_ordered_translation import (
    archived_controls,
    materialize,
    produce_one,
    validate_answer,
)
from scripts.write_visual_usage import png


def test_interleaved_domain_exchange_saved_states_and_resume(tmp_path):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE cases(cohort TEXT,id TEXT,row TEXT,blocks BLOB,PRIMARY KEY(cohort,id));
        CREATE TABLE images(digest TEXT PRIMARY KEY,bytes BLOB);
    """)
    cases = [
        SimpleNamespace(
            id=f"id{i}",
            domain="AB"[i % 2],
            component=str(i),
            png=png(Image.new("L", (32, 32), i)),
        )
        for i in range(4)
    ]

    def generate(raw):
        v = next(i for i, s in enumerate(cases) if s.png == raw)
        return dict(
            png=raw, stop="eos", length=1, blocks=np.full((1, 48), v, np.float32)
        )

    def controls(s):
        return {
            arm: (s.png, {"stop": "eos", "length": 1})
            for arm in ("genuine_free", "hybrid")
        }

    rows = [
        produce_one(db, "fresh", s, SimpleNamespace(generate=generate), controls)
        for s in cases
    ]
    for s, old in zip(cases, rows):
        assert produce_one(db, "fresh", s, None, None) == old
    with pytest.raises(ValueError, match="differs on resume"):
        produce_one(
            db,
            "fresh",
            SimpleNamespace(**(vars(cases[0]) | {"png": cases[1].png})),
            None,
            None,
        )
    materialize(db, "fresh", rows, tmp_path, "")
    results = json.loads((tmp_path / "emissions.json").read_text())["cases"]
    with ZipFile(tmp_path / "pixels.zip") as z:
        assert len(z.namelist()) == 4
        for i, row in enumerate(results):
            assert len(row["arms"]) == 4
            donor = cases[(i + 2) % 4]
            assert row["arms"]["exchanged"]["donor_id"] == donor.id
            assert z.read(row["arms"]["exchanged"]["png"] + ".png") == donor.png
            old = archived_controls(row, z)
            assert old["hybrid"][0] == cases[i].png
    with np.load(tmp_path / "ordered_states.npz") as f:
        assert f["offsets"].tolist() == list(range(5))
        assert f["blocks"][:, 0].tolist() == list(range(4))
    db.close()


def test_stop_and_pixel_contract():
    empty = png(Image.new("L", (1, 32), 255))
    validate_answer(empty, "eos", 0)
    for raw, stop, n in [
        (empty, "cap", 0),
        (empty, "eos", 1),
        (png(Image.new("L", (1, 32), 0)), "eos", 0),
    ]:
        with pytest.raises(ValueError):
            validate_answer(raw, stop, n)


def test_reject_tampered_archive_pixel():
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        raw = png(Image.new("L", (32, 32), 0))
        key = sha256(raw).hexdigest()
        z.writestr(key + ".png", b"other")
    with ZipFile(stream) as z, pytest.raises(ValueError, match="digest differs"):
        archived_controls({"arms": {"genuine_free": {"png": key}}}, z)
