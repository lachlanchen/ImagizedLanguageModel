from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.etym import prepare_definition_count_data as prep


def test_shared_wordings_removed_from_every_fold_and_sense_order_preserved():
    rows = []
    splits = {}
    for i in range(80):
        g = str(i)
        s = (
            "dev",
            "test",
            "train",
            "train",
            "train",
            "train",
            "train",
            "train",
            "train",
            "train",
        )[int(sha256(("definition-count-v1|" + g).encode()).hexdigest(), 16) % 10]
        splits.setdefault(s, g)
    for s, g in splits.items():
        for i, t in enumerate([["shared", s, "other " + s, s], ["shared"]]):
            rows.append(
                dict(
                    head="h",
                    base="b",
                    affix="x-",
                    base_gloss="g",
                    source="png",
                    id=s + str(i),
                    group=g,
                    definitions=t,
                )
            )
    _, after, shared = prep.partition(rows)
    assert shared == {"shared": {"train", "dev", "test"}}
    for split, kept in after.items():
        assert [(r["id"], r["definitions"]) for r in kept] == [
            (split + "0", [split, "other " + split])
        ]


def test_joint_test_archive_is_required_before_dev_reference_access(
    tmp_path, monkeypatch
):
    root = tmp_path
    pub = root / "source"
    native = root / "native"
    private = root / "private"
    for d in (pub, native, private):
        d.mkdir()
    monkeypatch.setattr(old, "ROOT", root)
    for key, val in dict(
        PUBLIC=pub,
        RECEIPT=pub / "preparation.json",
        PRIVATE=private,
        NATIVE=native,
        RESERVATION=root / "reservation.json",
        PROTOCOL=root / "protocol.md",
        FIT=root / "fit.json",
        _external_seal=None,
    ).items():
        monkeypatch.setattr(data, key, val)
    for p in (data.PROTOCOL, data.FIT):
        p.write_text("fixture")
    panels = {}
    for s in data.SPLITS:
        rows = []
        decisions = []
        images = {}
        for i in range(16):
            fields = dict(head=f"h{i}", base="b", affix="x-", base_gloss=f"gloss {i}")
            page = ink.source(**fields)
            key = old.digest(page)
            images[key] = page
            rows.append(dict(id=f"{s}-{i}", group=f"g{i}", source=key, **fields))
        panels[s] = [
            dict(id=r["id"], group=r["group"], source=r["source"], ordinal=i)
            for i, r in enumerate(rows)
        ]
        answer = ink.answer("word")
        images[old.digest(answer)] = answer
        for i, recipient in enumerate(rows):
            donor = rows[(i + 1) % len(rows)]
            swapped = ink.source(
                recipient["head"],
                recipient["base"],
                recipient["affix"],
                donor["base_gloss"],
            )
            images[old.digest(swapped)] = swapped
            decisions.append(
                dict(
                    id=recipient["id"],
                    group=recipient["group"],
                    source=recipient["source"],
                    exchanged_source=old.digest(swapped),
                    donor_id=donor["id"],
                    arms={
                        arm: dict(
                            text="word", length=1, stop="eos", png=old.digest(answer)
                        )
                        for arm in data.ARMS
                    },
                )
            )
        prep.write_rows(pub / (s + ".sources.jsonl.gz"), rows)
        prep.write_rows(
            private / (s + ".references.jsonl.gz"),
            [dict(id=r["id"], definitions=["private fixture"]) for r in rows],
        )
        prep.write_rows(native / (s + ".emissions.jsonl.gz"), decisions)
        with ZipFile(native / (s + ".pixels.zip"), "w") as z:
            for k, v in images.items():
                z.writestr(k + ".png", v)
    (pub / "panel.json").write_text(json.dumps(panels))

    def digest_files(d):
        return {p.name: old.sha(p) for p in d.iterdir()}

    data.RECEIPT.write_text(
        json.dumps(dict(files=digest_files(pub), private=digest_files(private)))
    )
    monkeypatch.setattr(data, "PREPARATION_SHA256", old.sha(data.RECEIPT))
    data.RESERVATION.write_text(
        json.dumps(dict(cases=panels, preparation_sha256=data.PREPARATION_SHA256))
    )
    monkeypatch.setattr(data, "RESERVATION_SHA256", old.sha(data.RESERVATION))
    seal = native / "freeze.json"
    seal.write_text(
        json.dumps(
            dict(
                files=digest_files(native),
                bindings={
                    str(p.relative_to(root)): old.sha(p)
                    for p in (data.RECEIPT, data.PROTOCOL, data.RESERVATION, data.FIT)
                },
            )
        )
    )
    with pytest.raises(ValueError):
        list(data.references("dev"))
    pin = old.sha(seal)
    data.authorize_references(pin)
    assert len(list(data.references("dev"))) == 16
    with (native / "test.pixels.zip").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Changed output test.pixels.zip"):
        next(data.references("dev"))
