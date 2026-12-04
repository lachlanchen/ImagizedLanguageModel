from copy import deepcopy
from io import BytesIO
from itertools import product

import numpy as np
from PIL import Image
import pytest

from scripts.reserve_obimd_sign_pair import donors, read_native, verify_source
from scripts.score_obimd_sign_pair import (
    arm_summary,
    check_answer,
    marks,
    paired,
    reading_kind,
)


def strip(vals):
    out = BytesIO()
    a = np.hstack([np.full((64, 64), v, dtype=np.uint8) for v in vals])
    Image.fromarray(a).save(out, format="PNG")
    return out.getvalue()


def test_exact_native_slots_and_missing_flank():
    cells = verify_source(strip([0, 0, 127, 127, 0, 255]), 6, 2)
    assert cells[0] == ("ink", bytes([255]) * 512) and cells[-1] == (
        "missing",
        bytes(512),
    )
    for vals in (
        [0, 255, 127, 127, 0, 0],
        [0, 0, 127, 127, 127, 0],
        [0, 0, 127, 127, 0, 128],
    ):
        with pytest.raises(ValueError):
            verify_source(strip(vals), 6, 2)


def test_donors_match_slow_cyclic_reference():
    for pieces in product("abc", repeat=5):
        seq = [
            dict(id=str(i), piece=p, length=6 + (i == 2), mask=2)
            for i, p in enumerate(pieces)
        ]
        mapping = donors(seq)
        for i, r in enumerate(seq):
            expected = next(
                (
                    s["id"]
                    for s in seq[i + 1 :] + seq[:i]
                    if s["piece"] != r["piece"] and s["length"] == r["length"]
                ),
                None,
            )
            assert mapping[r["id"]] == expected


def answer():
    return dict(
        labels=["A", "A"],
        top_pairs=[
            dict(labels=list(p), logp=-2 - i)
            for i, p in enumerate((("A", "A"), ("B", "A"), ("B", "B"), ("A", "B")))
        ],
        topk=[["B", "A"], ["A", "B"]],
        topk_logp=[[-0.6, -0.8], [-0.4, -1.2]],
        mode="learned",
        mask=1,
    )


def test_addressable_rank_and_joint_winner():
    a = answer()
    m = marks(a, ("B", "A"))
    assert (m["both"], m["left"], m["right"], m["joint_top5"], m["marginal_left"]) == (
        False,
        False,
        True,
        True,
        True,
    )
    m = marks(a, ("unknown", "A"))
    assert (
        not m["both"] and m["signs"] == 1 and not m["joint_top5"] and not m["top5_left"]
    )
    native = read_native(strip([0, 0]))
    bank = {"A": native[0][1], "B": b"b" * 512}
    check_answer(a, native, bank, 1, "learned")
    with pytest.raises(ValueError):
        check_answer(
            a, list(reversed([("ink", bank["B"]), native[0]])), bank, 1, "learned"
        )
    corrupted = deepcopy(a)
    corrupted["top_pairs"][0]["labels"] = ["B", "B"]
    with pytest.raises(ValueError):
        check_answer(corrupted, native, bank, 1, "learned")


def test_piece_macro_and_null_exchange():
    def case(p, a, b, e):
        return dict(
            piece=p,
            arms={
                k: {"both": v} if v is not None else None
                for k, v in (("learned", a), ("optical_count", b), ("exchanged", e))
            },
        )

    rows = [
        case("x", True, False, False),
        *[case("y", False, True, None) for _ in range(4)],
    ]
    d = paired(rows, "optical_count")
    assert (
        d["delta"] == 0
        and d["interval"] == [-1.0, 1.0]
        and (d["counts"]["gains"], d["counts"]["losses"]) == (1, 4)
    )
    e = paired(rows, "exchanged")
    assert (e["pieces"], e["groups"], e["delta"], e["interval"]) == (
        1,
        1,
        1.0,
        [1.0, 1.0],
    )
    assert paired(rows[1:], "exchanged")["interval"] is None
    assert arm_summary(rows, "learned")["piece_mean_both"] == 0.5


def test_edition_readings():
    assert [reading_kind(v) for v in ("言", "\ue001", "A", None)] == [
        "mapped_han",
        "private_use",
        "mapped_other",
        "unmapped",
    ]


def test_joint_freeze_precedes_either_join(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from zipfile import ZipFile
    import json
    from hashlib import sha256
    from scripts import score_obimd_sign_pair as score

    output = tmp_path / "scores"
    release = tmp_path / "release"
    prep = tmp_path / "data"
    for d in (output, release, prep):
        d.mkdir()

    def put(p, obj):
        p.write_text(json.dumps(obj))
        return sha256(p.read_bytes()).hexdigest()

    digest = lambda b: sha256(b).hexdigest()
    proto = tmp_path / "protocol"
    proto_sha = put(proto, "fixture")
    prep_sha = put(prep / "preparation.json", {})
    for key, val in dict(
        PUBLIC=output,
        DATA=prep,
        PROTOCOL=proto,
        PROTOCOL_SHA=proto_sha,
        ROOT=tmp_path,
        RELEASE=release,
        FREEZE=release / "freeze.json",
    ).items():
        monkeypatch.setattr(score, key, val)
    head = strip([0])
    line = strip([0, 0, 127, 127, 0, 0])
    reply = strip([0, 0])
    bits = bytes([255]) * 512
    bank = {"A": bits}
    monkeypatch.setattr(score.data, "exemplars", lambda: bank)
    monkeypatch.setattr(
        score.data, "inputs", lambda split: [SimpleNamespace(id=split, png=line)]
    )
    monkeypatch.setattr(
        score.data,
        "references",
        lambda split, **kwargs: [
            SimpleNamespace(
                id=split,
                mask_start=2,
                labels=("A",) * 6,
                targets=("A", "A"),
                readings=("言", None),
                target_bits=(bits, bits),
                glyph_ids=("1", "2"),
                parquet_rows=(0, 1),
            )
        ],
    )
    files = {"catalog.json": put(release / "catalog.json", {"A": digest(head)})}
    bindings = {"protocol": proto_sha, "data/preparation.json": prep_sha}
    for split, prefix in score.SPLITS.items():
        r = dict(
            id=split,
            piece=split,
            component=split,
            group=0,
            length=6,
            mask=2,
            source=digest(line),
            donor_id=None,
        )
        p = output / (prefix + "reservation.json")
        bindings[str(p.relative_to(tmp_path))] = put(
            p,
            dict(
                protocol_sha256=proto_sha,
                preparation_sha256=prep_sha,
                split=split,
                groups=1,
                cases=[r],
            ),
        )
        a = dict(
            labels=["A", "A"],
            top_pairs=[dict(labels=["A", "A"], logp=0)],
            png=digest(reply),
            mask=2,
            topk=[["A"], ["A"]],
            topk_logp=[[0], [0]],
        )
        c = dict(r, arms={k: dict(a, mode=k) for k in score.ORDINARY})
        c["arms"]["exchanged"] = None
        for key, obj in (("emissions.json", {"cases": [c]}), ("graph.json", {})):
            name = prefix + key
            files[name] = put(release / name, obj)
        name = prefix + "pixels.zip"
        with ZipFile(release / name, "w") as z:
            for b in (head, line, reply):
                z.writestr(digest(b) + ".png", b)
        files[name] = digest((release / name).read_bytes())
    seal = put(score.FREEZE, dict(files=files, bindings=bindings))
    cases, _ = score.authenticate(seal)
    for split, records in cases.items():
        score.score(split, records, seal, bank, ({("A", "A")}, {("A",) * 4}))
        report = json.loads((output / (split + ".result.json")).read_bytes())
        assert report["arms"]["learned"]["totals"]["both"] == 1
        assert report["passes"] is False and report["specimens"] == {
            "first_gain": None,
            "first_loss": None,
        }
    (release / "test_pixels.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed release"):
        score.authenticate(seal)
