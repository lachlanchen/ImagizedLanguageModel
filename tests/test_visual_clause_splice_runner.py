"""Run the public writer and four-arm evidence pipeline on a tiny constructed corpus."""

from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts import train_visual_clause_splice as runner
from scripts import write_visual_clause_splice as cli
from scripts.etym import prepare_clause_splice as data
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.natural_reason_data import runs


def native(row):
    case, text, targets = row
    return case, tuple(runs(text)), tuple(tuple(runs(t)) for t in targets)


def test_score_keeps_absent_and_extra_groups():
    targets = ((b"a",), (b"b",))
    assert runner.native_scores(targets[:1], targets) == dict(
        first=True, second=False, joint=False
    )
    assert runner.native_scores(targets + targets[:1], targets) == dict(
        first=True, second=True, joint=False
    )
    assert runner.native_scores(targets, targets) == dict(
        first=True, second=True, joint=True
    )


def test_complete_synthetic_pipeline_and_resume(tmp_path, monkeypatch):
    train = [
        ("tiny/train/1", "Red sings and hops .", ("Red sings .", "Red hops .")),
        ("tiny/train/2", "Blue ran and sat .", ("Blue ran .", "Blue sat .")),
        ("tiny/train/3", "Green ran and fell .", ("Green sings .", "Both sat .")),
    ]
    held = [
        ("tiny/test/1", "Ada ran and sat .", ("Ada ran .", "Ada sat .")),
        ("tiny/test/2", "Rue sang and danced .", ("Rue stopped .", "Rue danced .")),
        ("tiny/test/3", "Kim ran and fell .", ("Kim ran .", "fell .")),
    ]
    calls = []

    def samples(split):
        calls.append(split)
        return map(native, {"train": train, "test": held}[split])

    monkeypatch.setattr(data, "samples", samples)
    monkeypatch.setattr(
        data, "inputs", lambda split: (native(r)[:2] for r in {"test": held}[split])
    )
    monkeypatch.setattr(data, "originals", lambda split: iter({"test": held}[split]))
    monkeypatch.setattr(runner, "TRAIN", len(train))
    monkeypatch.setattr(runner, "HELD", len(held))
    monkeypatch.setattr(runner, "MASKED", 2)
    monkeypatch.setattr(runner, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(runner, "WORK", tmp_path / "work")
    monkeypatch.setattr(runner, "DEFAULT", tmp_path / "model.pkl")
    monkeypatch.setattr(
        runner, "bindings", lambda: {"fixture": "independent synthetic corpus"}
    )
    runner.WORK.mkdir()
    # Interrupt after publishing the early masked materials; resume from the same fit.
    original = runner.release_panel

    def interrupt(*args):
        original(*args)
        assert (runner.PUBLIC / "panel.json").exists() and not (
            runner.PUBLIC / "fit.json"
        ).exists()
        raise InterruptedError

    monkeypatch.setattr(runner, "release_panel", interrupt)
    with pytest.raises(InterruptedError):
        runner.run()
    monkeypatch.setattr(runner, "release_panel", original)
    runner.run()
    runner.run()
    assert calls.count("train") == 1
    meta = runner.read(runner.PUBLIC / "fit.json")
    rows = runner.read(runner.PUBLIC / "emissions.json")
    panel = runner.read(runner.PUBLIC / "panel.json")
    assert (meta["training"], meta["training_reachable"], meta["training_opening"]) == (
        3,
        2,
        2,
    )
    assert (meta["held"], meta["reachable"], meta["no_copy_reachable"]) == (3, 2, 1)
    assert [r["id"] for r in rows] == [r[0] for r in held]
    assert [r["reachable"] for r in rows] == [True, False, True]
    assert (
        meta["restored_plans"] == 4
        and meta["model_bytes"] == runner.DEFAULT.stat().st_size
    )
    for name, expected in meta["files"].items():
        assert runner.sha(runner.PUBLIC / name) == expected
    assert all(v["id"] is None for v in rows[-1]["arms"].values())
    ids = {v["id"] for r in rows[:2] for v in r["arms"].values()}
    assert len(panel) == len(ids) and {p["id"] for p in panel} == ids
    review = {p["id"]: p for p in panel}
    with ZipFile(runner.PUBLIC / "answers.zip") as z, ZipFile(
        runner.PUBLIC / "panel_images.zip"
    ) as masked:
        members = {p[k]["png"] for p in panel for k in ("source", "answer")}
        assert set(masked.namelist()) == members
        assert b"CC BY-SA 4.0" in masked.comment and b"DiscoFuse" in z.comment
        for item in panel:
            assert set(item) == {"id", "source", "answer"}
            assert set(item["source"]) == {"text", "png"} and set(item["answer"]) == {
                "groups",
                "png",
            }
            for part, texts in (
                ("source", [item["source"]["text"]]),
                ("answer", item["answer"]["groups"]),
            ):
                member = item[part]["png"]
                blob = masked.read(member)
                assert (
                    z.read(member) == blob
                    and sha256(blob).hexdigest() + ".png" == member
                )
                assert groups_from_png(blob) == list(map(runs, texts))
        for i, row in enumerate(rows):
            assert set(row["arms"]) == set(runner.ARMS)
            for arm, v in row["arms"].items():
                groups = tuple(map(tuple, groups_from_png(z.read(v["image"] + ".png"))))
                assert all(
                    v[k] == a
                    for k, a in runner.native_scores(groups, native(held[i])[2]).items()
                )
                if i < 2:
                    assert review[v["id"]]["answer"]["png"] == v["image"] + ".png"
                if arm == "boundary":
                    assert (
                        len(groups) == 1
                        and groups[0] == native(held[i])[1]
                        and not v["joint"]
                    )
        for arm in runner.ARMS:
            assert meta["exact"][arm]["joint"] == sum(
                row["arms"][arm]["joint"] for row in rows
            )
        band = meta["band"]
        assert band["arms"]["ordered"]["image"] == runner.band_case()[2]
        for arm, flags in (("copy", []), ("no_copy", ["--no-copy"])):
            output = tmp_path / (arm + ".png")
            cli.main(
                [str(runner.BAND), str(output), "--model", str(runner.DEFAULT), *flags]
            )
            assert output.read_bytes() == z.read(band["arms"][arm]["image"] + ".png")
            with pytest.raises(FileExistsError):
                cli.main(
                    [
                        str(runner.BAND),
                        str(output),
                        "--model",
                        str(runner.DEFAULT),
                        *flags,
                    ]
                )


def test_rejects_two_source_clauses():
    from ilm.visual_lm.grounded_ink import render_answer

    with pytest.raises(ValueError, match="one nonempty"):
        cli.source_words(render_answer([runs("A ."), runs("B .")]))
