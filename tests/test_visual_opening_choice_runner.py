"""Exercise one-fit recovery, a complete source-only freeze and masked native readback."""

from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

from scripts import train_visual_opening_choice as r


class TinyWriter:
    fits = 0
    metadata = {"supervision": {"cut": 2}}

    @classmethod
    def fit(cls, rows, *, period):
        cls.fits += 1
        assert period == r.word(".")
        assert len(list(rows)) == 2
        return cls()

    def save(self, path):
        path.write_bytes(b"fixture")


def test_freeze_precedes_any_targets_and_survives_restart(tmp_path, monkeypatch):
    def path(name):
        return tmp_path / name

    for name, value in dict(
        PUBLIC=path("public"),
        WORK=path("work"),
        WEIGHTS=path("model.pkl"),
        OLD_FIT=path("old.json"),
        BANK=path("bank.json"),
        PREPARATION=path("prep.json"),
        TRAIN=2,
        HELD=3,
        MASKED=2,
        ROOT=tmp_path,
    ).items():
        monkeypatch.setattr(r, name, value)
    r.WORK.mkdir()
    r.PUBLIC.mkdir()
    data = SimpleNamespace(DATA=path("inputs"), PNGS="sources.zip")
    data.DATA.mkdir()
    data.raw = ["A ran and sat .", "B ran and sat .", "C ran and sat ."]
    data.inputs = lambda split: (
        (str(i), tuple(r.runs(t))) for i, t in enumerate(data.raw)
    )
    data.source_texts = lambda split: ((str(i), t) for i, t in enumerate(data.raw))
    with ZipFile(data.DATA / data.PNGS, "x") as z:
        for _, words in data.inputs("test"):
            blob = r.ink_png(r.picture(words))
            z.writestr(ZipInfo(sha256(blob).hexdigest() + ".png"), blob)

    def group(words):
        return (words[:2] + (r.word("."),), words[:1] + words[3:])

    def infer(image):
        words = r.source_words(image)
        for arm in r.ARMS:
            yield arm, (words,) if arm == "boundary" else group(words), {}

    monkeypatch.setattr(r, "writers", lambda _: infer)
    band_words = tuple(r.runs("D ran and sat ."))
    band_page = r.picture(band_words)
    band = ("band", band_words, "D ran and sat .", r.ink_png(band_page))
    seal = {
        arm: {"image": sha256(r.ink_png(r.render_answer(groups))).hexdigest()}
        for arm, groups, _ in infer(band_page)
    }
    r.save(
        r.OLD_FIT,
        {"band": {"arms": {"copy": seal["splice"], "boundary": seal["boundary"]}}},
    )
    r.save(r.BANK, {"entries": [{"first_spelling": []}]})

    train = [
        (f"train/{i}", words, group(words))
        for i, words in list(data.inputs("test"))[:2]
    ]
    data.samples = (
        lambda split: iter(train)
        if split == "train"
        else pytest.fail("Held references opened early")
    )
    TinyWriter.fits = 0
    bound = {"hashes": "synthetic"}
    folder, stats = r.checkpoint(TinyWriter, data.samples, bound, band_words)
    frozen = r.freeze(data, folder, stats, band)
    assert frozen["calls"] == 16
    assert r.checkpoint(TinyWriter, data.samples, bound, band_words) == (folder, stats)
    assert TinyWriter.fits == 1
    monkeypatch.setattr(r, "writers", lambda _: pytest.fail("Already frozen"))
    assert r.freeze(data, folder, stats, band) == frozen

    masked = r.read(r.PUBLIC / "panel.json")
    assert len(masked) == len({row["id"] for row in masked}) == 4
    with ZipFile(r.PUBLIC / "panel_images.zip") as z:
        for item in masked:
            assert set(item) == {"id", "source", "answer"}
            assert set(item["source"]) == {"text", "png"} and set(item["answer"]) == {
                "groups",
                "png",
            }
            for k, lines in (
                ("source", [item["source"]["text"]]),
                ("answer", item["answer"]["groups"]),
            ):
                blob = z.read(item[k]["png"])
                assert sha256(blob).hexdigest() + ".png" == item[k]["png"]
                assert r.groups_from_png(blob) == [r.runs(s) for s in lines]

    bank = path("artifacts/opening_choice/data/test.targets.zip")
    bank.parent.mkdir(parents=True)
    bank.write_bytes(b"test bank fixture")
    r.save(r.PREPARATION, {"files_sha256": {"test.targets.zip": r.sha(bank)}})

    def targets(split):
        assert r.verified_files(r.PUBLIC, "source_freeze.json") == frozen
        return ((sid, group(words)) for sid, words in data.inputs(split))

    data.targets = targets
    r.release(data, folder, stats, frozen)
    result = r.verified_files(r.PUBLIC, "fit.json")
    assert (
        result["exact"]["choice"]["joint"] == 3
        and result["exact"]["boundary"]["joint"] == 0
    )
    assert result["paired_joint_vs_choice"]["boundary"]["gain"] == 3
    assert r.sha(r.WEIGHTS) == stats["weights"]
    rows = r.read(r.PUBLIC / "emissions.json")
    assert all(rows[-1]["arms"][a]["id"] is None for a in r.ARMS)
    assert len({rows[0]["arms"][a]["id"] for a in r.ARMS}) == 2


def test_incomplete_production_fit_cannot_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path)
    (tmp_path / "production_started.json").write_text("{}")
    with pytest.raises(FileExistsError):
        r.checkpoint(TinyWriter, None, {}, ())


def test_mismatched_freeze_is_rejected(tmp_path):
    r.save(tmp_path / "source_freeze.json", {"files": {"panel.json": "wrong"}})
    (tmp_path / "panel.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="Changed"):
        r.verified_files(tmp_path, "source_freeze.json")
