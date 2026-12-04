"""Keep original image bytes and complete donor records together across the two writers."""
import gzip
import json
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import Network, Writer
from ilm.derivational_definition_baseline import Baseline, induce
from scripts import freeze_visual_derivative as release


def test_native_exchange_and_units(tmp_path):
    torch.set_num_threads(1)
    fields = [
        ("singer", "sing", "-er", "produce a melody"),
        ("speaker", "speak", "-er", "use a voice"),
    ]
    rows = []
    fit = []
    for i, values in enumerate(fields):
        src = dict(zip(ink.FIELDS, values))
        src.update(id=str(i), group=str(i), source=release.digest(ink.source(*values)))
        rows.append(src)
        target = "one who can " + src["base"]
        fit.append(dict(src, targets=[target], programs=[induce(src, target)]))
    addresses = [dict(id=r["id"], group=r["group"], source=r["source"], donor_id=str(1-i))
                 for i, r in enumerate(rows)]
    roster = tmp_path / "dev.sources.jsonl.gz"
    raw = "\n".join(json.dumps(r) for r in addresses).encode()
    roster.write_bytes(gzip.compress(raw))
    net = Network(np.zeros((3, ink.FEATURES), dtype=np.float32), 2, 16)
    writer = Writer(net, ["one"], ["one"])
    known = {r["targets"][0] for r in fit}
    with patch.object(release, "ASSESSMENT", tmp_path), patch.object(release.data, "inputs", return_value=rows):
        counts = release.freeze_split(tmp_path, "dev", writer, Baseline(fit), known)
    assert counts["rows"] == counts["families"] == 2
    with gzip.open(tmp_path / "dev.emissions.jsonl.gz", "rt") as stream:
        cases = list(map(json.loads, stream))
    with ZipFile(tmp_path / "dev.pixels.zip") as images:
        for i, case in enumerate(cases):
            assert case["arms"]["exchanged"] == cases[1-i]["arms"]["masked"]
            assert case["arms"]["nearest"]["text"] == fit[i]["targets"][0]
            assert case["arms"]["base"]["text"] == rows[i]["base_gloss"]
            for arm in case["arms"].values():
                assert arm["length"] == len(arm["text"].split())
                assert images.read(arm["png"] + ".png") == ink.answer(arm["text"])
