from hashlib import sha256
from io import BytesIO
from itertools import chain
import json
from PIL import Image

from scripts import review_tla_translation as review
from scripts import reserve_tla_translation as reserve
from scripts import score_tla_translation as score
from scripts.etym import tla_translation_data as data


def test_source_reservation_order_and_components():
    rows = [dict(id=str(i), component="urn:ẖ" + str(i // 2)) for i in range(80)]
    selected = reserve.select(rows, "dev", "tla-meaning-v1", 24)
    assert selected == reserve.select(rows[::-1], "dev", "tla-meaning-v1", 24)
    assert len({r["component"] for r in selected}) == 24
    assert selected != reserve.select(rows, "test", "tla-meaning-v1", 24)
    expected = sorted(
        rows,
        key=lambda r: sha256(
            json.dumps(
                ["tla-meaning-v1", "dev", r["component"], r["id"]],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).digest(),
    )
    seen = set()
    assert (
        selected
        == [
            r
            for r in expected
            if r["component"] not in seen and not seen.add(r["component"])
        ][:24]
    )


def test_exact_tiling_and_formula_strata():
    bits = b"c" * 1024
    k = sha256(bits).hexdigest()
    for seq in ((), ((k,),), ((), (k,), (), (k, k), ())):
        raw = data.pack(seq, {k: bits})
        assert reserve.decode(raw) == seq and data.read(raw) == seq
    train = {("eins", "zwei", "drei", "vier.")}
    assert (
        score.classify_formula([{"target_text": "eins zwei drei"}], train)
        == "all_short"
    )
    assert (
        score.classify_formula([{"target_text": "eins zwei drei vier"}], train)
        == "no_match"
    )
    assert (
        score.classify_formula([{"target_text": "eins zwei drei vier."}], train)
        == "match"
    )


def synthetic():
    def png(t):
        im = Image.new("L", (max(1, len(t)), 2), 255)
        im.putpixel((0, 0), len(t) % 254)
        b = BytesIO()
        im.save(b, format="PNG")
        return b.getvalue()

    source = png("source")
    h = sha256(source).hexdigest()
    r = dict(
        id="artifact",
        source=h,
        component="c",
        split="dev",
        primary_sample=True,
        changed_sample=False,
        formula="all_short",
        references=[dict(text="Er spricht.")],
        arms={},
    )
    for arm in score.ARMS + ("qwen",):
        r["arms"][arm] = dict(
            text="Er spricht." if arm != "exchanged" else "Nie.",
            stop="eos" if arm == "qwen" else "end_of_template",
        )
    return png, r, source


def test_shared_presentation_dedup_and_reviewer_opaque_ids():
    render, r, source = synthetic()
    cards, key, members = review.make_packet(
        [r], {r["source"]: source}, b"1" * 32, render
    )
    assert len(cards) == 2 and len(key) == 2
    assert sorted(chain.from_iterable(v["arms"] for v in key.values())) == sorted(
        score.ARMS + ("qwen",)
    )
    assert all(
        "arms" not in c and "component" not in c and "stop" not in c for c in cards
    )
    assert all(c["answer_png"] + ".png" in members for c in cards)
    _, key2, _ = review.make_packet([r], {r["source"]: source}, b"2" * 32, render)
    assert key.keys().isdisjoint(key2)
    r.update(primary_sample=False, changed_sample=True)
    assert review.selection(r) == ("learned", "nearest")


def test_partial_and_null_changed_panel_do_not_pass():
    _, r, _ = synthetic()
    votes = {
        (r["id"], a): dict(
            stopped_whole=a == "learned",
            fidelity="whole" if a == "learned" else "partial",
            stop="end_of_template",
            uncertain=False,
        )
        for a in score.ARMS + ("qwen",)
    }
    stats = review.reduce_panel([r], votes)
    assert (
        stats["passes"]
        and not stats["changed_repairs_qualified"]
        and stats["changed"]["n"] == 0
    )
    assert stats["paired"]["nearest"]["counts"]["gains"] == 1
    r.update(changed_sample=True)
    assert not review.reduce_panel([r], votes)["changed_repairs_qualified"]


def test_clipped_glyph_chrf_and_edit_matches():
    from scripts.measure_tla_wording import chrf2, match_span

    assert chrf2("abc", "abc") == 1
    assert chrf2("", "a") == 0
    assert chrf2("a", "aa") == 5 / 9
    assert chrf2("aaa", "abb") == (1 / 9)
    assert match_span(("a", "b"), ("x", "a", "b"))
    assert not match_span(("b", "a"), ("a", "b"))
    assert match_span((), ("x",)) is None
