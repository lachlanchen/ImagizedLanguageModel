import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ilm import derivative_ink as ink
from ilm import derivative_source_adapter as optics


def save(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def test_exact_font_and_malformed_pages():
    args = ("happiest", "happy", "-est", "feeling pleased")
    serif = ink.source(*args, face="alternate")
    canonical, fields = optics.canonicalize(serif, "alternate")
    assert canonical == ink.source(*args)
    assert fields == dict(zip(ink.FIELDS, args))
    assert optics.canonicalize(canonical, "primary")[0] == canonical
    with pytest.raises(ValueError):
        optics.canonicalize(serif, "primary")
    a = optics.grid(serif)
    mixed = a.copy()
    mixed[:24, :16] = optics.grid(canonical)[:24, :16]
    with pytest.raises(ValueError):
        optics.canonicalize(save(mixed), "alternate")
    a[0, 0] = 17
    with pytest.raises(ValueError):
        optics.canonicalize(save(a), "alternate")
    padded = np.pad(optics.grid(serif), ((0, 0), (0, 16)), constant_values=255)
    with pytest.raises(ValueError):
        optics.canonicalize(save(padded), "alternate")


def test_typed_and_image_plans(tmp_path):
    base = [
        sys.executable,
        "-m",
        "scripts.define_derivative",
        "--plan-only",
        "--known-face",
        "alternate",
    ]
    typed = tmp_path / "typed"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            *base,
            "--head",
            "reuse",
            "--base",
            "use",
            "--affix=re-",
            "--base-gloss",
            "put to use",
            "--face",
            "alternate",
            "--out-dir",
            str(typed),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    png = tmp_path / "image"
    subprocess.run(
        [*base, "--image", str(typed / "source.png"), "--out-dir", str(png)],
        cwd=root,
        check=True,
        capture_output=True,
    )
    for n in ("effective.png", "source.png"):
        assert (png / n).read_bytes() == (typed / n).read_bytes()
    a, b = [json.loads((folder / "trace.json").read_bytes()) for folder in (typed, png)]
    for k in ("decoded_fields", "effective_sha256", "input_sha256"):
        assert a[k] == b[k]
    assert a["input_sha256"] != a["effective_sha256"]
    assert not (png / "answer.png").exists()
