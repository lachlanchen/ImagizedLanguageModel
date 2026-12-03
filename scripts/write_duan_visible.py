"""Generate a commentary image conditioned on the visible ink in a lemma PNG."""

import argparse
from collections import ChainMap
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ilm.spatial_ink import SpatialInk
from ilm.visual_lm.duan_page import pack_note, read_reply
from ilm.visual_lm.duan_visible_copy import Model, Source
from scripts import duan_ink, write_duan_glyph as prior

INK_RESULT = prior.ROOT / "references/evidence/duan_spatial_ink/result.json"


def restore():
    law = json.loads(INK_RESULT.read_bytes())
    card = json.loads((prior.MODEL.parent / "fit.json").read_bytes())
    if sha256(duan_ink.STATE.read_bytes()).hexdigest() != law["byte_model_sha256"]:
        raise ValueError("Unexpected spatial model")
    if sha256(prior.MODEL.read_bytes()).hexdigest() != card["model_sha256"]:
        raise ValueError("Unexpected language checkpoint")
    with np.load(duan_ink.STATE, allow_pickle=False) as fin:
        spatial = SpatialInk(fin["frequencies"])
    return Model(prior.restore(prior.MODEL), spatial, law["remaining_mass"])


def write(model, image, mode="full"):
    keys, palette = read_reply(image)
    output, stop = Source(model, keys, palette).generate(mode)
    answer = (
        pack_note(output, ChainMap(palette, model.writer.palette))
        if output
        else Image.new("L", (32, 32), 255)
    )
    return answer, dict(sequence=output, stop=stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lemma", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("global", "no_copy", "full"), default="full")
    args = parser.parse_args()
    with Image.open(args.lemma) as image:
        answer, trace = write(restore(), image, args.arm)
    answer.save(args.output, format="PNG")
    print(trace["stop"], len(trace["sequence"]))
