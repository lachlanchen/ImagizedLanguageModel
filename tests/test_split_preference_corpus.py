"""Replay all qualified language preferences against the writer's actual optical grammar."""

from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.prepare_split_preferences import PUBLIC, examples
from scripts.train_discourse_twins import DATA, ROOT

CORPUS = ROOT / "datasets/visual_split_alternatives/pictured_alternatives.zip"


def test_released_corpus():
    with ZipFile(CORPUS) as archive:
        tiles = np.load(BytesIO(archive.read("glyphs.npy")), allow_pickle=False)
        rows = list(map(json.loads, archive.read("rows.jsonl").splitlines()))
    assert len({r["family"] for r in rows}) == len(rows) == 2141
    assert tiles.shape == (85, 32, 32) and tiles.dtype == np.uint8
    assert all(ink.any() for ink in tiles)
    assert sum(r["accepted"] is not None for r in rows) == 24
    assert sum(all(r["reachable"].values()) for r in rows) == 1117


@pytest.mark.skipif(not (DATA / "glyphs.npy").exists(), reason="Requires the full registered optical index")
def test_complete_preferred_image_sequences():
    import torch
    from torch.nn import functional as F
    from ilm.visual_lm.discofuse_writer import DiscourseWriter
    from ilm.visual_lm.discourse_actions import WordImages, batch_for, PAD

    ink = WordImages(DATA)
    model = DiscourseWriter()
    expected = {r["family"]: r for r in json.loads((PUBLIC / "writer_integration.json").read_bytes())["examples"]}
    seen = set()
    for family, preferred, options in examples(CORPUS, ink):
        arms = [preferred, *(a for a in options if a != preferred)]
        batch = batch_for(ink, [options[a] for a in arms])
        scores = model.sequence_logp(batch)
        assert scores.isfinite().all()
        loss = -scores[0] if len(arms) == 1 else F.softplus(scores[1] - scores[0])
        model.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads) and any(torch.count_nonzero(g) for g in grads)
        assert expected[family]["preferred"] == preferred
        assert expected[family]["surface_positions"] == batch["targets"].ne(PAD).sum().item()
        seen.add(family)
    assert seen == set(expected)
    assert sum(1 for _ in examples(CORPUS, ink, paired_only=True)) == 7


@pytest.mark.skipif(not (DATA / "glyphs.npy").exists(), reason="Requires the registered optical index")
def test_extended_reviews_are_usable_in_training():
    from ilm.visual_lm.discourse_actions import WordImages, batch_for
    from scripts.etym.export_reviewed_split_labels import OUT, records

    assert list(map(json.loads, OUT.read_bytes().splitlines())) == list(records())
    ink = WordImages(DATA)
    total = paired = 0
    for _, winner, options in examples(CORPUS, ink, expanded=True):
        assert winner in options
        batch_for(ink, list(options.values()))
        paired += len(options) == 2
        total += 1
    assert (total, paired) == (33, 18)
