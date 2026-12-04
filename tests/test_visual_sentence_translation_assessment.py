from types import SimpleNamespace

import numpy as np
import pytest

from scripts import reserve_visual_sentence_translation as reserve
from scripts import review_visual_sentence_translation as review
from scripts import score_visual_sentence_translation as score


def test_component_reservation_ignores_source_file_iteration_within_domain():
    rows = [
        dict(
            id=f"{d}-{i}",
            domain=d,
            component=f"{d}-c{i}",
            zh_ink=f"{d}-s{i}",
            png_sha256=f"{d}-p{i}",
            member=f"{d}-{i}.png",
        )
        for d in reserve.DOMAINS
        for i in range(128)
    ]
    selected = reserve.select(rows)
    assert len({r["id"] for r in selected}) == 32
    assert [r["domain"] for r in selected] == ["tatoeba"] * 16 + ["kaikki"] * 16
    assert reserve.select(rows[:128][::-1] + rows[128:][::-1]) == selected
    rows[130]["component"] = rows[4]["component"]
    with pytest.raises(ValueError, match="component"):
        reserve.select(rows)


def test_max_of_alternatives_and_pessimistic_ties():
    x = np.array([1, 0], dtype=np.float32)
    y = np.array([0, 1], dtype=np.float32)
    queries = np.stack([x, y, [0, 0]])
    groups = [np.stack([y, 2 * x]), np.stack([-y]), np.stack([y])]
    ranks, cosine, ties = score.group_ranks(queries, groups)
    assert ranks.tolist() == [1, 3, 3]
    assert cosine.tolist() == [1, -1, 0]
    assert ties.tolist() == [0, 0, 2]
    assert score.group_ranks(np.stack([x, x]), [np.stack([x]), np.stack([3 * x])])[0].tolist() == [2, 2]
    with pytest.raises(ValueError, match="Zero reference"):
        score.group_ranks(np.stack([x]), [np.array([[0, 0]])])


def test_partial_omitted_or_capped_reply_fails_whole_gate_and_pool_is_stratified():
    panel = []
    votes = {}
    for d in reserve.DOMAINS:
        for i in range(16):
            ident = f"{d}/{i}"
            c = {"id": ident, "domain": d, "arms": {}}
            panel.append(c)
            for arm in score.ARMS:
                stop = "copied_end" if arm in {"nearest", "lexical"} else "eos"
                if arm == "hybrid" and i == 2:
                    stop = "cap"
                c["arms"][arm] = {"length": 2, "stop": stop, "png": "x"}
                votes[ident, arm] = dict(
                    id=arm + ident,
                    fidelity="supported",
                    grammatical="yes",
                    complete="yes",
                    specific="yes",
                    omission="no"
                    if (arm == "hybrid" and i < 3) or (arm == "nearest" and i == 0)
                    else "yes",
                    unsupported="no",
                    partial="yes",
                    ambiguous="no",
                )
    stats, rows = review.summarize(panel, votes)
    assert len(rows) == 192 and stats["passed"]
    assert stats["arms"]["hybrid"]["all"]["stopped_whole"] == 4
    assert stats["arms"]["hybrid"]["all"]["visible_whole"] == 6
    assert stats["paired"]["hybrid_vs_nearest"]["all"]["gains"] == 2
    assert stats["paired"]["hybrid_vs_nearest"]["all"]["both"] == 2
    assert stats["first"]["first_gain_hybrid_vs_nearest"] == "tatoeba/1"
    for d in reserve.DOMAINS:
        votes[f"{d}/1", "nearest"]["omission"] = "no"
    stats, _ = review.summarize(panel, votes)
    assert not stats["passed"]
    assert stats["paired"]["hybrid_vs_nearest"]["ci95"] == [0, 0]


def test_two_masks_keep_same_answer_on_different_sources_separate():
    panel = [
        dict(id=str(i), source="picture" + str(i), arms={arm: {"png": "same"} for arm in score.ARMS})
        for i in range(2)
    ]
    refs = {str(i): SimpleNamespace(source_text="中文") for i in range(2)}
    args = (panel, {"same": ("glyph",)}, refs, {"glyph": ["x"]})
    ca, ka, ma = review.pack(*args, b"one")
    cb, kb, mb = review.pack(*args, b"two")
    assert len(ca) == len(cb) == 2 and set(ka).isdisjoint(kb) and ma == mb
    assert set(ca[0]) == {"id", "source", "source_png", "answer", "answer_png"}
    assert all(len(v["arms"]) == 6 for v in ka.values())


def test_physical_alternatives_count_once_and_vectors_use_their_original_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "PUBLIC", tmp_path)
    cases = []
    refs = []
    vectors = {}
    for d in reserve.DOMAINS:
        for i in range(2):
            ident = f"{d}/{i}"
            cases.append(
                dict(
                    id=ident,
                    domain=d,
                    arms={
                        arm: {
                            "png": "y",
                            "length": 1,
                            "stop": "cap" if arm == "shuffled_free" else "eos",
                        }
                        for arm in score.ARMS
                    },
                )
            )
            ids = (ident + "/a", ident + "/b")
            refs.append(
                SimpleNamespace(
                    original_ids=ids,
                    teacher_indices=(0, 1),
                    target_keys=(("x",), ("y",)),
                    credits=("a", "b"),
                )
            )
            vectors.update({rid: np.eye(2)[i] for rid in ids})

    class Cache(dict):
        rows = {rid: ("translation", idx) for ref in refs for idx, rid in enumerate(ref.original_ids)}

    students = {arm: np.tile(np.eye(2), (2, 1)) for arm in score.STUDENTS}
    score.score(cases, {"y": ("y",)}, students, refs, Cache(vectors), "seal", {("y",)})
    result = score.a.read(tmp_path / "scores.json")["domains"]["all"]
    assert result["alternatives"] == 8 and result["arms"]["genuine_free"]["exact"] == 4
    assert result["arms"]["shuffled_free"]["exact"] == 0
    assert result["ranks"]["genuine"]["strict_top1"] == 4 and result["paired_top1"]["both"] == 4


def test_retrieval_controls_must_replay_their_attested_training_rows():
    arms = {arm: dict(png="a", row_id="original") for arm in score.ARMS}
    cases = [dict(arms=arms)]
    pixels = {"a": ("one",)}
    assert score.fit_membership(cases, pixels, [SimpleNamespace(id="original", en=("one",))]) == {
        ("one",)
    }
    with pytest.raises(ValueError, match="differs from original FIT"):
        score.fit_membership(cases, pixels, [SimpleNamespace(id="original", en=("other",))])


def test_original_png_to_two_ballots_and_join(tmp_path, monkeypatch):
    from hashlib import sha256
    import io
    from zipfile import ZipFile
    from PIL import Image

    for module, name in ((score, "RELEASE"), (review, "PRIVATE"), (score, "PUBLIC")):
        folder = tmp_path / name
        folder.mkdir()
        monkeypatch.setattr(module, name, folder)

    def image(z, shade):
        buf = io.BytesIO()
        Image.new("L", (32, 32), shade).save(buf, format="PNG")
        payload = buf.getvalue()
        h = sha256(payload).hexdigest()
        z.writestr(h + ".png", payload)
        return h

    sources = []
    with ZipFile(score.RELEASE / "pixels.zip", "w") as z:
        for i in range(32):
            sources.append(image(z, i))
        english = image(z, 111)
    pixels = score.a.read_pixels(score.RELEASE / "pixels.zip")
    cases = []
    refs = []
    for i, h in enumerate(sources):
        ident = f"source-{i}"
        cases.append(
            dict(
                id=ident,
                domain=reserve.DOMAINS[i // 16],
                source=h,
                arms={
                    arm: dict(
                        png=english,
                        length=1,
                        stop="copied_end" if arm in ("nearest", "lexical") else "eos",
                    )
                    for arm in score.ARMS
                },
            )
        )
        refs.append(SimpleNamespace(id=ident, source_text="甲"))
    res = {"panel": cases}
    review.send_packets(cases, pixels, res, refs, {pixels[english][0]: ["x"]}, "synthetic-freeze")
    seals = {}
    for role in review.ROLES:
        root = review.PRIVATE / role
        packet = score.a.read(root / "packet.json")
        with ZipFile(root / "images.zip") as imgs:
            assert (
                len(imgs.namelist()) == 33
                and sha256(imgs.read(english + ".png")).hexdigest() == english
            )
        assert len(packet["cards"]) == 32
        votes = [
            dict(
                id=c["id"],
                sense_zh="甲",
                cue="甲",
                reason="Synthetic fixture.",
                fidelity="supported",
                complete="yes",
                specific="yes",
                grammatical="yes",
                omission="no",
                unsupported="no",
                partial="yes",
                ambiguous="no",
            )
            for c in packet["cards"]
        ]
        score.a.save(
            root / "ballot.json",
            score.a.encode(
                dict(
                    reviewer=role,
                    familiarity="Synthetic test",
                    packet_sha256=score.a.hashfile(root / "packet.json"),
                    votes=votes,
                )
            ),
        )
        seals[role] = score.a.hashfile(root / "ballot.json")
    score.a.save(score.PUBLIC / "scores.jsonl.gz", b"fixture")
    score.a.save(
        score.PUBLIC / "scores.json",
        score.a.encode(
            dict(
                freeze_sha256="synthetic-freeze",
                rows_sha256=score.a.hashfile(score.PUBLIC / "scores.jsonl.gz"),
            )
        ),
    )
    review.join(cases, pixels, res, "synthetic-freeze", seals)
    result = score.a.read(score.PUBLIC / "result.json")
    assert result["unique_cards"] == 32 and not result["primary_gate"]
    assert result["readers"]["primary"]["arms"]["hybrid"]["all"]["stopped_whole"] == 32
    assert result["agreement"]["visible_whole"]["equal"] == 32
    assert len(score.a.read(score.PUBLIC / "review" / "secondary" / "joined.json")) == 192
