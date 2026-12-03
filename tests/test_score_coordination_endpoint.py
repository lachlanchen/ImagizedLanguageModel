from scripts.score_coordination_endpoint import grade, paired


def test_participant_requires_exact_opening_and_first_resumed_word():
    targets = ((1, 2, 3, 0), (1, 2, 4, 5))
    action = (3, 4, 2)
    assert grade(targets, targets, action) == dict(
        first=True, second=True, joint=True, participant=True
    )
    assert not grade((targets[0], (1, 4, 5)), targets, action)["participant"]
    assert not grade((targets[0], (1, 2, 3, 4, 5)), targets, action)["participant"]
    assert grade((targets[0], (1, 2, 4, 7)), targets, action)["participant"]
    assert not grade((targets[0],), targets, action)["participant"]


def test_paired_exact_counts_and_two_sided_probability():
    rows = [dict(learned=dict(joint=True), one_word=dict(joint=False))] * 6
    assert paired(rows, "one_word", "joint") == dict(gains=6, losses=0, p=0.03125)
    assert paired([], "one_word", "joint") == dict(gains=0, losses=0, p=1)


def test_malformed_reference_retains_authenticated_source():
    from hashlib import sha256
    from scripts.score_coordination_endpoint import held_fields

    loc = dict(source_text_sha256=sha256(b"Source ink").hexdigest())
    assert held_fields(b"Source ink\t\tbroken\n", loc) == ["Source ink", ""]
    assert held_fields(b"Source ink\t\t\xff\n", loc) == ["Source ink", ""]
