from scripts.assess_tla_open_forms import FIELDS, aggregate, summarize_arm, stratum


def word(key, component, recipient_hit, nearest_hit, *, gold="x", freq=1):
    answer = dict(zip(FIELDS, (gold, "a", "b", "c")))
    reader = {}
    for arm, hit in (
        ("backoff", recipient_hit),
        ("nearest", nearest_hit),
        ("bag", nearest_hit),
        ("original", None),
        ("frequency", False),
        ("context_only", False),
    ):
        predicted = {**answer, "lemma_id": "x" if hit else "z"}
        if hit is None:
            predicted = dict.fromkeys(FIELDS)
        reader[arm] = summarize_arm(
            dict(
                predicted=predicted,
                joint_map=list(predicted.values()),
                dictionary=None,
                status="unknown_form" if hit is None else "ok",
            ),
            answer,
            {},
        )
    return dict(
        id=key,
        component=component,
        line_id=key,
        gold=answer,
        oov=True,
        fit_lemma_count=freq,
        unseen_sign_cells=0,
        gold_tuple_in_fit=False,
        arms=reader,
    )


def test_equal_component_not_pooled_and_all_missing_remain():
    rows = [word("first", "alpha", True, False)]
    rows.extend(word(str(i), "beta", False, True) for i in range(3))
    rows.append(word("unavailable", "beta", True, True, gold=None, freq=0))
    result = aggregate(rows, "dev")
    metrics = result["comparisons"]["nearest"]
    assert (
        metrics["gains"],
        metrics["losses"],
        metrics["neither"],
        metrics["both"],
    ) == (1, 3, 1, 0)
    assert metrics["component_mean"] == 0.125
    assert result["counts"]["unavailable"]["backoff"]["lemma_id"] == 0
    assert result["counts"]["unseen"]["original"]["answered"] == 0
    assert not result["passed"]
    assert stratum(word("rare", "c", True, False, freq=4)) == "rare_1_to_4"
    assert stratum(word("common", "c", True, False, freq=5)) == "frequent_5_plus"


def test_dictionary_wording_can_agree_on_different_ids():
    entry = {"status": "german", "wording": ["Haus"]}
    dictionary = {"A": entry, "B": entry}
    gold = dict(zip(FIELDS, ("A", "y", "NOUN", "G")))
    pred = {**gold, "lemma_id": "B"}
    rec = summarize_arm(
        dict(
            predicted=pred, joint_map=list(gold.values()), dictionary=entry, status="ok"
        ),
        gold,
        dictionary,
    )
    assert rec["wording_correct"] and rec["hits"]["joint_map"]
    assert not (rec["hits"]["lemma_id"] or rec["correct_id_with_wording"])


def test_empty_oov_cohort():
    result = aggregate([], "test")
    assert result["comparisons"]["bag"]["interval95"] is None
    assert not result["passed"]
