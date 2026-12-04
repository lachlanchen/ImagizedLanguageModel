import base64
import json
from hashlib import sha256

import pytest

from scripts import reserve_tla_glossary_assessment as reserve
from scripts import review_tla_glossary_assessment as review
from scripts import score_tla_glossary_assessment as score


def test_component_then_source_then_wrapped_donor():
    rows = [
        dict(
            id=str(i),
            component="c" + str(i // 3),
            context=[[1, ["schön"]]],
            focal=[],
            changed=True,
        )
        for i in range(90)
    ]
    rows.append(dict(id="other", component="x", context=[], focal=[], changed=False))

    def digest(v):
        return sha256(
            json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()
        ).digest()

    c, chosen = reserve.contrast_panel("test", rows)
    assert c == dict(
        sources=91, components=31, changed_sources=90, changed_components=30
    )
    expected = sorted(
        {r["component"] for r in rows if r["changed"]},
        key=lambda g: digest(["tla-cue-component-v1", "test", g]),
    )[:16]
    assert [r["component"] for r in chosen] == expected
    assert [r["id"] for r in chosen] == [
        min(
            (r["id"] for r in rows if r["component"] == g),
            key=lambda id_: digest(["tla-cue-source-v1", "test", g, id_]),
        )
        for g in expected
    ]
    assert reserve.contrast_panel("test", rows[::-1]) == (c, chosen)
    rows[-1]["changed"] = True
    with pytest.raises(ValueError):
        reserve.contrast_panel("test", rows)


def test_recipient_image_and_visible_glossary_both_authenticate():
    src = b"original pixels"
    cues = [[1, ["Inschrift"]]]
    obj = dict(
        options=dict(temperature=0, num_predict=128, seed=20261212),
        messages=[
            dict(role="system", content=score.SYSTEM),
            dict(
                role="user",
                content=score.USER_PREFIX + "\n" + reserve.compact(cues).decode(),
                images=[base64.b64encode(src).decode()],
            ),
        ],
    )
    score.verify_request(reserve.compact(obj), cues, src)
    with pytest.raises(ValueError):
        score.verify_request(reserve.compact(obj), [], src)
    with pytest.raises(ValueError):
        score.verify_request(reserve.compact(obj), cues, b"donor pixels")


def test_partial_and_ties_and_deduplication():
    rows = [
        dict(id="a", component="c", corpus="earlier", row=6),
        dict(id="b", component="d", corpus="earlier", row=5),
    ]
    votes = {}
    for r in rows:
        for arm in reserve.ARMS:
            good = (r["id"], arm) in {("a", "context"), ("b", "focal")}
            votes[r["id"], arm] = dict(
                stopped_whole=good,
                fidelity="whole" if good else "partial",
                uncertain=False,
                stop="eos",
                stored_fit_wording=False,
            )
    result = review.summarize(rows, votes)
    assert not result["passes"]
    assert result["first"] == dict(first_gain="a", first_loss="b", first_partial="b")
    assert result["paired"]["focal"]["counts"] == dict(
        common=0, neither=0, gains=1, losses=1
    )
    assert not review.natural("cap")
    for r in rows:
        r.update(
            source=sha256(r["id"].encode()).hexdigest(),
            references=[dict(text="Er kommt.")],
            arms={a: dict(text="Gleich.") for a in reserve.ARMS},
        )
    images = {r["source"]: r["id"].encode() for r in rows}
    cards, key, _ = score.mask_cards(rows, images, b"1" * 32)
    assert len(cards) == 2 and all(
        v["arms"] == list(reserve.ARMS) for v in key.values()
    )
    assert all(
        set(c) == {"id", "source_png", "references", "answer", "answer_png"}
        for c in cards
    )
    assert set(key).isdisjoint(score.mask_cards(rows, images, b"2" * 32)[1])


def test_ballot_recount_preserves_same_reply_with_different_stops(
    tmp_path, monkeypatch
):
    # Equal visible words receive one grade; a capped arm still cannot earn stopped whole.
    from scripts import assess_visual_usage as audit
    from scripts.review_tla_translation import zip_bytes

    monkeypatch.setattr(review, "PRIVATE", tmp_path)
    raw = b"source fixture"
    digest = sha256(raw).hexdigest()
    row = dict(
        id="a",
        split="dev",
        component="c",
        source=digest,
        references=[dict(text="Er kommt.")],
        arms={
            arm: dict(
                text="Er kommt.",
                png="example",
                stop="cap" if arm == "focal" else "eos",
                stored_fit_wording=False,
            )
            for arm in reserve.ARMS
        },
    )
    cards, key, members = score.mask_cards([row], {digest: raw}, b"3" * 32)
    assert len(cards) == 1
    folder = tmp_path / "primary"
    audit.save(folder / "images.zip", zip_bytes(members))
    images_digest = audit.hashfile(folder / "images.zip")
    audit.save(
        folder / "packet.json",
        audit.encode(dict(cards=cards, images_sha256=images_digest)),
    )
    packet_digest = audit.hashfile(folder / "packet.json")
    keypath = tmp_path / "keys/primary.json"
    audit.save(keypath, audit.encode(key))
    vote = dict(
        id=cards[0]["id"],
        fidelity="whole",
        intelligible=True,
        uncertain=False,
        reason="Das Kommen ist wiedergegeben.",
    )
    ballot = dict(
        reviewer="fixture",
        familiarity="fixture",
        packet_sha256=packet_digest,
        votes=[vote],
    )
    audit.save(folder / "ballot.json", audit.encode(ballot))
    ballot_digest = audit.hashfile(folder / "ballot.json")
    meta = dict(
        packet=packet_digest, key=audit.hashfile(keypath), images=images_digest, cards=1
    )
    seal = dict(packets=dict(primary=meta))
    votes, _, _ = review.score_ballot("primary", ballot_digest, seal, [row])
    assert (
        len(votes) == 5
        and votes["a", "context"]["stopped_whole"]
        and not votes["a", "focal"]["stopped_whole"]
    )
    with pytest.raises(ValueError):
        review.score_ballot("primary", "0" * 64, seal, [row])
