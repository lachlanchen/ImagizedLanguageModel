import hashlib
import io
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from scripts import assess_visual_usage as assess


def setup_pair():
    return dict(
        conditional=[-1.0, -2.0], head_only=[-0.5, -1.5], calibrated=[-0.5, -0.5]
    )


def test_scores_use_source_order_on_ties_and_never_force_a_pair():
    scores = setup_pair()
    choices = {k: {"index": 0, "png": "a"} for k in assess.CHOICES}
    assess.check_choices(scores, choices, ["a", "b"])
    choices["calibrated"] = dict(index=1, png="b")
    with pytest.raises(ValueError, match="argmax"):
        assess.check_choices(scores, choices, ["a", "b"])


def test_contrast_can_be_positive_with_no_complete_pair():
    conditional = [[-1.0, -4.0], [-1.5, -3.0]]
    assert assess.discrimination(conditional, [0, 1]) == pytest.approx(0.75)
    assert assess.discrimination(conditional[::-1], [1, 0]) == pytest.approx(0.75)
    counts = assess.paired(
        np.array([[True, False], [True, True]]),
        np.array([[False, True], [False, True]]),
        np.zeros((20, 2), dtype=int),
    )
    assert (counts["gains"], counts["losses"], counts["neither"]) == (1, 0, 1)


def test_verify_native_strips_distinguishes_empty_and_one_space(tmp_path):
    key = hashlib.sha256(bytes(1024)).hexdigest()
    hashes = []
    path = tmp_path / "images.zip"
    with ZipFile(path, "w") as z:
        for width in (1, 32):
            buf = io.BytesIO()
            Image.new("L", (width, 32), 255).save(buf, format="PNG")
            blob = buf.getvalue()
            hashes.append(hashlib.sha256(blob).hexdigest())
            z.writestr(hashes[-1] + ".png", blob)
    assert assess.read_pixels(path) == {hashes[0]: (), hashes[1]: (key,)}
    with ZipFile(path, "a") as z:
        z.writestr("bogus.png", b"not the named content")
    with pytest.raises(ValueError, match="digest"):
        assess.read_pixels(path)


def test_eos_and_pixels_both_required_for_free_exact():
    assert assess.free_exact(("a",), ("a",), "eos")
    assert not assess.free_exact(("a",), ("a",), "cap")
    assert not assess.free_exact(("a", "b"), ("a",), "eos")


def usage_fixture():
    pixels = {p: tuple(p) for p in ("字", "甲字", "乙字", "a", "b")}
    src = dict(
        id="head",
        head=("字",),
        head_text="字",
        examples=[
            dict(id=str(j), keys=tuple(p), text=p)
            for j, p in enumerate(("甲字", "乙字"))
        ],
        candidates=[
            dict(id=str(j), keys=tuple(p), text=p) for j, p in enumerate(("a", "b"))
        ],
    )
    case = dict(
        id="head",
        head="字",
        examples=[],
        candidates=[dict(id=str(j), png=p) for j, p in enumerate("ab")],
    )
    for j, p in enumerate(("甲字", "乙字")):
        conditional = [-1.0, -2.0] if j == 0 else [-3.0, -2.0]
        ix = int(np.argmax(conditional))
        choices = {
            a: dict(
                index=(ix if a in ("calibrated", "conditional") else 0),
                png="ab"[ix if a in ("calibrated", "conditional") else 0],
            )
            for a in assess.CHOICES
        }
        case["examples"].append(
            dict(
                id=str(j),
                png=p,
                choices=choices,
                free={
                    a: dict(
                        png="ab"[ix] if a == "conditioned" else "a",
                        stop="eos",
                        length=1,
                    )
                    for a in assess.FREE
                },
                scores=dict(
                    conditional=conditional,
                    head_only=[-1.0, -1.0],
                    calibrated=[v + 1 for v in conditional],
                ),
            )
        )
    return case, src, pixels


def test_native_like_end_to_end_join_and_reversed_pair():
    c, s, p = usage_fixture()
    assess.verify_inputs([c], [s], p)
    train = [dict(head=("他",), example=("山", "字"), gloss=("b",), translation=None)]
    ledger, overlap = assess.evaluate(
        [c], [s], [dict(id="head", targets=[0, 1])], p, train
    )
    report = assess.summarize(ledger, overlap)
    assert report["choice"]["arms"]["calibrated"]["both"] == 1
    assert report["choice"]["arms"]["exchange"]["both_reversed"] == 1
    assert report["choice"]["paired"]["count_prior"]["gains"] == 1
    assert report["free"]["arms"]["conditioned"]["both"] == 1
    assert report["free"]["arms"]["exchange"]["individual"] == 0
    assert (
        overlap["head_surfaces_seen"] == 0
        and overlap["head_surfaces_inside_train_example"] == 1
    )
    assert not report["selection_criterion"]  # Only one head.
    assert report["specimen_ids"]["choice_first_failure"] is None
    c["examples"][0]["choices"]["calibrated"]["png"] = "b"
    with pytest.raises(ValueError, match="Wrong answer PNG"):
        assess.verify_inputs([c], [s], p)


def test_two_review_phases_hide_options_and_require_sealed_free_ballot(
    tmp_path, monkeypatch
):
    import json
    from scripts import review_visual_usage as review

    c, s, tiles = usage_fixture()
    seqs = {}
    names = {}
    with ZipFile(tmp_path / "pixels.zip", "w") as z:
        for i, (key, seq) in enumerate(tiles.items()):
            image = Image.new("L", (32 * len(seq), 32), 240 - i)
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw = buf.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            names[key] = digest
            z.writestr(digest + ".png", raw)
            seqs[digest] = seq
    c["head"] = names[c["head"]]
    for e in c["candidates"] + c["examples"]:
        e["png"] = names[e["png"]]
        for f in list(e.get("free", {}).values()) + list(e.get("choices", {}).values()):
            f["png"] = names[f["png"]]
    readings = {char: (char,) for seq in tiles.values() for char in seq}
    monkeypatch.setattr(assess, "authenticate", lambda *_: ([c], [s], seqs, readings))
    loc = tmp_path / "masked"
    fhash, n = review.prepare("F", tmp_path, loc, "freeze")
    assert 2 <= n <= 6
    with pytest.raises(ValueError, match="Seal the free ballot"):
        review.prepare("C", tmp_path, loc, "freeze")
    free = assess.read(loc / "F/packet.json")
    assert all("options" not in row and "arms" not in row for row in free["cards"])
    votes = [
        dict(
            id=row["id"],
            sense_zh="字義",
            reason="Fixture",
            cue="字",
            fidelity="possible",
            complete_specific="no",
            unsupported="no",
            ambiguity="yes",
        )
        for row in free["cards"]
    ]
    fpath = loc / "F/ballot.json"
    fpath.write_text(
        json.dumps(
            dict(
                votes=votes, reviewer="fixture", familiarity="none", packet_sha256=fhash
            )
        )
    )
    fh = assess.hashfile(fpath)
    chash, cn = review.prepare("C", tmp_path, loc, "freeze", fh)
    assert cn == 2
    cp = assess.read(loc / "C/packet.json")
    assert all("answer" not in row and "target" not in row for row in cp["cards"])
    cv = [
        dict(
            id=r["id"],
            sense_zh="字義",
            reason="Fixture",
            cue="字",
            ambiguity="yes",
            ratings={p["id"]: "supported" for p in r["options"]},
        )
        for r in cp["cards"]
    ]
    cpath = loc / "C/ballot.json"
    cpath.write_text(
        json.dumps(
            dict(
                votes=cv, reviewer="fixture", familiarity="read F", packet_sha256=chash
            )
        )
    )
    ld, _ = assess.evaluate([c], [s], [dict(id="head", targets=[0, 1])], seqs, ())
    result, rows = review.reduce_votes(
        ld,
        review.load_votes("F", loc, fh, "freeze"),
        review.load_votes("C", loc, assess.hashfile(cpath), "freeze"),
    )
    assert len(rows) == 2 and result["choices"]["calibrated"]["both"] == 1
    assert result["free"]["conditioned"]["both"] == 0 and result[
        "number_supported"
    ] == {2: 2}
