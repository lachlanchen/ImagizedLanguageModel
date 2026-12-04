from scripts.reserve_tla_word_reading import assign, subset
from scripts.score_tla_word_reading import compare, contrast, FIELDS, ARMS, summarize


def test_isolated_largest_component_and_duplicates():
    largest, held = subset({"giant": 1000, **{str(i): i + 1 for i in range(86)}})
    assert largest == "giant" and len(set(held)) == 24 and largest not in held

    def line(i, source):
        return dict(
            id=str(i),
            source_sha256=source,
            component="c" + str(i),
            words=[dict(id=str(i), position=0, form_sha256="x")],
        )

    rows = [line(0, "same"), line(1, "same"), line(2, "other")]
    assign(rows)
    assert [r["words"][0]["donor_id"] for r in rows] == ["2", "2", "0"]


def test_contrast_two_readings_ceiling_and_unknown_retained():
    rows = []
    for i, (gold, maj, donor) in enumerate(
        (("A", "A", "B"), ("B", "A", "A"), ("Z", None, None))
    ):
        goldfields = {k: gold for k in FIELDS}
        predictions = {
            arm: {k: v for k in FIELDS}
            for arm, v in zip(ARMS, (gold if maj else None, maj, maj, donor))
        }
        if donor is None:
            predictions["exchanged"] = None
        rows.append(
            dict(
                id=str(i),
                line=str(i),
                component=str(i),
                source=str(i),
                form="x" if maj else "y",
                stratum="multiple_fit_ids" if maj else "unseen_form",
                reading_seen=bool(maj),
                target=goldfields,
                arms=predictions,
            )
        )
    pairs, forms = contrast(rows)
    assert forms == len(pairs) == 1 and pairs[0]["correct_members"] == dict(
        context=2, focal=1, majority=1, pair_swap=0
    )
    result, _ = summarize(rows)
    elem = result["strata"]["all"]["fields"]["lemma_id"]
    assert (
        elem["context"]["eligible"],
        elem["context"]["answered"],
        elem["context"]["correct"],
    ) == (3, 2, 2)
    assert result["whole"]["context"]["lemma_id"]["correct"] == 2
    assert result["passes"] is False  # lower bound for context vs focal is exactly zero
    assert compare([], "exchanged")["component"]["ci95"] is None
