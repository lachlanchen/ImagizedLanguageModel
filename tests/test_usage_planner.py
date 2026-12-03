from hashlib import sha256
import json
import sys
from zipfile import ZipFile

import joblib
import pytest

from ilm.visual_lm import usage_planner as core
from scripts import (
    freeze_usage_planner as freezer,
    train_usage_planner as training,
    write_usage_planner as cli,
)


def inputs():
    blobs = [bytes([i]) + bytes(1023) for i in range(16)]
    keys = [sha256(b).hexdigest() for b in blobs]
    ink = dict(zip(keys, blobs, strict=True))

    def seq(indices):
        return tuple(keys[i] for i in indices)

    h = seq([1])
    rows = [
        dict(head=h, example=seq(x), gloss=seq(y))
        for x, y in (
            ([10, 1, 3], [3, 4, 5]),
            ([11, 1, 6], [7, 8, 9]),
            ([12, 1, 3], [3, 4, 5]),
        )
    ]
    directions = [(0, 1, rows[0]["gloss"], 1), (1, 0, rows[1]["gloss"], 1)]
    return rows, ink, core.Planner.fit(rows, [(0, 3)] * 3, [4, 4, 1], directions, ink)


def test_source_contrast_and_checkpoint(tmp_path):
    rows, ink, m = inputs()
    for r in rows[:2]:
        ans, ret, trace = m.native(
            core.output_png(r["head"], ink), core.output_png(r["example"], ink)
        )
        assert ans == ret == r["gloss"] == trace["anchor"]
    # All-new shapes have no vectoriser feature. Both decisions use training priors.
    assert m.predict(("new",), ("unseen",))[0:2] == (rows[0]["gloss"], rows[0]["gloss"])
    f = tmp_path / "model.joblib"
    joblib.dump(m, f)
    restored = core.Planner.load(f)
    assert restored.predict(rows[0]["head"], rows[0]["example"]) == m.predict(
        rows[0]["head"], rows[0]["example"]
    )


def test_pair_priority_case_alias_and_retrieval_only():
    def encode(word):
        return tuple("a" if c == "а" else c for c in word)

    def row(i, g, t):
        return dict(
            id=str(i),
            head=("h",),
            example=(str(i),),
            gloss=encode(g),
            translation=encode(t),
        )

    raw = [
        dict(id=str(i), gloss=g, translation=t)
        for i, (g, t) in enumerate(
            [
                ("zzz red", "zzz red"),
                ("blue", "blue"),
                ("map", "mаp"),
                ("the", "of"),
                ("green", "hue"),
            ]
        )
    ]
    rows = [row(i, r["gloss"], r["translation"]) for i, r in enumerate(raw)]
    links = [
        dict(id="0", spans={"red": {"gloss": [[4, 7]]}}),
        dict(id="1", spans={"blue": {"gloss": [[0, 4]]}}),
    ]
    pairs = [dict(rows=["0", "1"], witnesses=[["red"], ["blue"]])]
    spans, weights, dirs, stats = training.training_targets(rows, raw, links, pairs)
    assert spans == [(4, 7), (0, 4), (0, 3), None, (0, 5)] and weights == [
        4,
        4,
        2,
        0,
        1,
    ]
    assert dirs == [(0, 1, tuple("red"), 1), (1, 0, tuple("blue"), 1)]
    assert stats == dict(
        qualified_pair=2, shared_translation=1, gloss_only=1, retrieval_only=1
    )


def test_native_archive_exchange_old_stop_and_cli(tmp_path, monkeypatch):
    rows, ink, m = inputs()
    originals = tmp_path / "original.zip"
    with ZipFile(originals, "w") as z:
        seen = set()

        def pic(seq):
            raw = core.output_png(seq, ink)
            label = sha256(raw).hexdigest()
            if label not in seen:
                z.writestr(label + ".png", raw)
                seen.add(label)
            return label

        h = pic(rows[0]["head"])
        roster = [
            dict(
                id="h",
                head=h,
                examples=[
                    dict(
                        id=str(i),
                        png=pic(r["example"]),
                        prior=dict(png=pic(()), length=0, stop="eos"),
                    )
                    for i, r in enumerate(rows[:2])
                ],
            )
        ]
    out = freezer.release(m, roster, originals, tmp_path)
    a, b = out["cases"][0]["examples"]
    assert a["arms"]["exchanged"]["png"] == b["arms"]["planned"]["png"]
    assert (
        a["arms"]["exchanged"]["donor_id"] == "1"
        and not a["arms"]["prior"]["verbatim_train"]
    )
    with ZipFile(tmp_path / "pixels.zip") as z:
        for name, png in (("head", h), ("example", a["png"])):
            (tmp_path / name).write_bytes(z.read(png + ".png"))
        model = tmp_path / "planner.joblib"
        joblib.dump(m, model)
        answer, trace = tmp_path / "reply.png", tmp_path / "trace.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "cli",
                "--model",
                str(model),
                "--head",
                str(tmp_path / "head"),
                "--example",
                str(tmp_path / "example"),
                "--output",
                str(answer),
                "--trace",
                str(trace),
            ],
        )
        cli.main()
        assert answer.read_bytes() == z.read(a["arms"]["planned"]["png"] + ".png")
        assert json.loads(trace.read_bytes())["stop"] == "eos"
    with pytest.raises(ValueError, match="query input"):
        roster[0]["examples"][0]["candidate"] = None
        freezer.release(m, roster, originals, tmp_path)
