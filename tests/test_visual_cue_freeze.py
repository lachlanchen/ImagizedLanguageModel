"""Verify the two-source contrast, raw blank output and authentic archived controls."""

from io import BytesIO
from hashlib import sha256
from zipfile import ZipFile

import pytest
import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import write_visual_usage as cli
from scripts.freeze_visual_cue import release


def test_native_control_and_exchange(tmp_path):
    torch.set_num_threads(1)
    ink = bytes([255]) * 1024
    paper = bytes(1024)
    photos = [
        cli.png(motor.image_from_ink(xs)) for xs in ([ink], [paper], [ink, paper], [])
    ]
    ids = [sha256(blob).hexdigest() for blob in photos]
    one_word = (motor.key(paper),)
    inv = motor.Inventory([ink, paper], [7, 8])
    model = CueWriter(
        inv, motor.Config(width=8, heads=2, layers=1, ff=12), [one_word]
    ).eval()
    with torch.no_grad():
        model.out.weight.zero_()
        model.out.bias.zero_()
        model.out.bias[0] = 10.0
    model.save(tmp_path, inv)
    writers = {arm: CueWriter.load(tmp_path) for arm in ("true_cue", "swapped_cue")}
    prior = dict(png=ids[3], length=0, stop="eos")
    retrieval = dict(png=ids[1], length=1, stop="eos", verbatim_train=True)
    row = dict(
        id="head",
        head=ids[0],
        examples=[dict(id=str(i), png=p, prior=prior) for i, p in enumerate(ids[1:3])],
    )
    control = dict(
        id=row["id"],
        head=row["head"],
        examples=[
            dict(
                id=x["id"],
                png=x["png"],
                arms=dict(
                    prior=dict(**prior, verbatim_train=False), retrieval=retrieval
                ),
            )
            for x in row["examples"]
        ],
    )
    with ZipFile(tmp_path / "controls.zip", "w") as z:
        for name, raw in zip(ids, photos, strict=True):
            z.writestr(name + ".png", raw)
    with ZipFile(tmp_path / "controls.zip") as z, ZipFile(
        BytesIO(), "w"
    ) as out, torch.inference_mode():
        case = release([row], [control], z, out, writers, {one_word})["cases"][0]
        for example, mate in zip(
            case["examples"], reversed(case["examples"]), strict=True
        ):
            assert example["arms"]["true_cue"] == dict(**prior, verbatim_train=False)
            assert example["arms"]["retrieval"] == retrieval
            assert example["arms"]["exchanged"] == dict(
                **example["arms"]["true_cue"], donor_id=mate["id"]
            )
        control["examples"][0]["id"] = "foreign usage"
        with ZipFile(BytesIO(), "w") as out, pytest.raises(ValueError, match="order"):
            release([row], [control], z, out, writers, {one_word})
