from dataclasses import replace

import pytest

from scripts.audit_tla_cue_support import Pair, counts, input_key, selection, serialize


def row(i, group, changed):
    return Pair(
        str(i),
        group,
        "01" * 32,
        "left",
        "right" if changed else "left",
        changed,
        2,
        int(changed),
        0,
        int(changed),
    )


def test_literal_utf8_projection():
    first, pos = serialize([[2, ["groß", "Weiß", "groß"]]], 2)
    assert first == '[[2,["groß","Weiß","groß"]]]'.encode() and len(pos) == 1
    for alternative in (
        [[2, ["Weiß", "groß", "groß"]]],
        [[1, ["groß", "Weiß", "groß"]]],
        [[2, ["groß", "Weiß"]]],
        [],
    ):
        other, _ = serialize(alternative, 2)
        assert first != other and input_key("01" * 32, first) != input_key(
            "01" * 32, other
        )
    assert input_key("01" * 32, first) != input_key("02" * 32, first)
    with pytest.raises(ValueError):
        serialize([[1, ["one"]], [1, ["second"]]], 2)
    with pytest.raises(ValueError):
        serialize([[3, ["third"]]], 2)


def test_unconditional_and_conditioned_denominators():
    cases = [
        row(1, "a", True),
        row(2, "a", False),
        row(3, "a", False),
        row(4, "b", True),
    ]
    stats = counts(cases, 3)
    assert stats["source_rate_ceiling"]["value"] == 0.5
    assert stats["component_any_flip_ceiling"]["value"] == 2 / 3
    assert stats["equal_component_mean_source_rate_ceiling"]["value"] == 2 / 3
    assert stats["max_total_discordant"] == 2
    assert counts([], 3)["source_rate_ceiling"]["value"] is None
    assert counts([], 3)["component_any_flip_ceiling"]["value"] == 0


def test_split_gate_and_selection():
    rows = [row(i, str(i // 2), True) for i in range(36)]
    cohorts = {"dev": rows, "test": rows[::-1]}
    picks = selection(cohorts)
    assert all(len({r.component for r in rs}) == 16 for rs in picks.values())
    assert picks == selection({k: rs[::-1] for k, rs in cohorts.items()})
    suppressed = [replace(r, changed=int(r.component) < 15) for r in rows]
    assert selection(dict(dev=rows, test=suppressed)) == {"dev": [], "test": []}


def test_native_word_reconstruction_and_cue_disagreement():
    from collections import Counter
    from hashlib import sha256
    from io import BytesIO
    from PIL import Image
    from scripts.audit_tla_cue_support import check_source, compact

    image = Image.new("L", (96, 32), 255)
    image.putpixel((37, 4), 0)
    buf = BytesIO()
    image.save(buf, format="PNG")
    raw = buf.getvalue()
    src = sha256(raw).hexdigest()
    ink = bytearray(1024)
    ink[4 * 32 + 5] = 255
    glyph = sha256(ink).hexdigest()
    original = dict(
        id="fixture", component="g", png_sha256=src, source=[[], [glyph], []]
    )
    word = dict(
        word=1,
        position=0,
        start=1,
        end=2,
        form_sha256=sha256(compact([glyph])).hexdigest(),
        context="reading-a",
        focal="reading-b",
        context_wording=["identisch"],
        focal_wording=["identisch"],
    )
    row_data = dict(
        id="fixture",
        component="g",
        source=src,
        words=[word],
        context=[[1, ["identisch"]]],
        focal=[[1, ["identisch"]]],
        changed=False,
    )
    counted = check_source(row_data, original, raw, Counter())
    assert (
        counted.left_key == counted.right_key
        and not counted.changed
        and counted.lemma_differences == 1
    )
    with pytest.raises(ValueError, match="cue differs"):
        check_source(dict(row_data, focal=[], changed=True), original, raw, Counter())
    with pytest.raises(ValueError, match="Word trace"):
        check_source(
            dict(row_data, words=[dict(word, start=0)]), original, raw, Counter()
        )
