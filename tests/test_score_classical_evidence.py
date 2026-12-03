from scripts.score_classical_evidence import agreement, paired, whole


def test_direct_quotation_requires_the_specific_relation_and_a_complete_supported_answer():
    good = dict(
        support="direct",
        relation="supported",
        complete="yes",
        specific="yes",
        wrong_topic="no",
        other_unsupported="no",
        attribution_error="no",
    )
    assert whole(good) and whole(good | {"support": "inferred"})
    for k, v in dict(
        support="lemma_only",
        relation="missing",
        complete="no",
        specific="no",
        wrong_topic="yes",
        other_unsupported="indeterminate",
        attribution_error="yes",
    ).items():
        assert not whole(good | {k: v})


def test_paired_and_chance_corrected_agreement():
    assert paired(
        [{"learned": True, "base": False}, {"learned": False, "base": True}], "base"
    ) == dict(both=0, gains=1, losses=1, neither=0)
    assert agreement([("yes", "yes")])["kappa"] is None
    assert agreement([(0, 0), (1, 1)])["kappa"] == 1
    assert agreement([(0, 1), (1, 0)])["kappa"] == -1
