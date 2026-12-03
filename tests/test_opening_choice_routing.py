from scripts.audit_opening_choice_routing import choose, summarize


def test_source_rule_uses_confidences_support_abstention_and_pixel_ties():
    plan = dict(action="bank", cut_mass=1, resume_mass=1, opening_mass=0.3)
    boundary = dict(split=True, support=1)
    assert choose(plan, boundary, False) == (0.15, "choice")
    assert choose(plan, boundary, True) == (0.15, "boundary")
    assert choose(plan, dict(split=True, support=3), False)[1] == "boundary"
    assert choose(plan, dict(split=False), False) == (1.0, "choice")
    assert choose(dict(action="identity"), dict(split=False), False) == (
        0.0,
        "boundary",
    )


def test_summarize_counts_whole_outputs_and_ranks_discordant_pairs_with_ties():
    def row(choice, boundary, score, pick):
        return dict(
            choice=dict(joint=choice, first=True, second=choice),
            boundary=dict(joint=boundary, first=True, second=boundary),
            valid=True,
            score=score,
            pick=pick,
            identical_png=False,
        )

    rows = [
        row(True, True, 0.5, "boundary"),
        row(True, False, 0.2, "choice"),
        row(False, True, 0.2, "choice"),
        row(False, True, 0.1, "boundary"),
        row(False, False, 0.0, "boundary"),
        dict(valid=False, pick="boundary", identical_png=True),
    ]
    result = summarize(rows)
    joint = result["metrics"]["joint"]
    assert result["valid"] == 5 and result["pages"] == 6
    assert joint["paired"] == dict(both=1, choice_only=1, boundary_only=2, neither=1)
    assert joint["correct"] == dict(choice=2, boundary=3, rule=3)
    assert joint["ceiling"] == 4 and joint["best_fixed"] == 3
    assert joint["rule_gains"] == joint["rule_losses"] == joint["paired_p"] == 1
    assert result["metrics"]["first"]["ceiling"] == 5
    assert result["auc"] == 0.75 and result["positive_negative_pairs"] == 2
    assert summarize(rows[-1:])["auc"] is None
