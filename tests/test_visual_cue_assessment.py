from scripts import assess_visual_cue_writer as evaluate
from scripts import assess_visual_usage_planner as prior


def fixture():
    panel = []
    for i in range(32):
        head = str(i)
        queries = []
        for j in range(2):
            uid = f"{head}/{j}"
            arms = {
                arm: dict(png=uid, stop="eos", length=1, verbatim_train=(j == 0))
                for arm in evaluate.ARMS
            }
            queries.append(dict(id=uid, png=uid, arms=arms))
        panel.append(dict(id=head, head=head, examples=queries))
    return panel


def vote(full):
    return dict(
        id="opaque",
        fidelity="supported" if full else "possible",
        specific="yes",
        grammatical="yes",
        complete="yes",
        unsupported="no",
        partial_cue="yes",
        ambiguous="no",
    )


def test_genuine_must_beat_all_three_controls_cap_and_keyword_do_not_count():
    panel = fixture()
    votes = {}
    for c in panel:
        for i, q in enumerate(c["examples"]):
            for arm in evaluate.ARMS:
                full = arm in ("true_cue", "prior") or i == 0
                votes[c["id"], q["id"], arm] = vote(full)
            q["arms"]["prior"]["stop"] = "cap"
    res, joined = evaluate.summarize(panel, votes)
    assert len(joined) == 320 and res["passed"]
    assert (
        res["arms"]["prior"]["counts"]["visible_whole"] == 64
        and res["arms"]["prior"]["whole"] == 0
    )
    assert (
        res["arms"]["true_cue"]["both"] == 32
        and res["paired"]["swapped_cue"]["usage_gains"] == 32
    )
    assert res["paired"]["swapped_cue"]["individual_rate"]["ci95"] == [0.5, 0.5]
    assert "first_gain_vs_swapped_cue" in res["specimens"]
    for (c, q, arm), v in votes.items():
        if arm == "retrieval":
            v.update(fidelity="supported")
    assert not evaluate.summarize(panel, votes)[0]["passed"]
    assert not prior.visible_whole(vote(False))


def test_independent_mask_keys_and_source_local_duplicates():
    panel = fixture()
    texts = {(c["id"], q["id"]): ("字", "用字") for c in panel for q in c["examples"]}
    pixels = {q["png"]: ("x",) for c in panel for q in c["examples"]}
    args = (panel, pixels, {"panel": panel}, texts, {"x": ("X",)})
    ca, ma, imgs = evaluate.build_cards(*args, b"first")
    cb, mb, other = evaluate.build_cards(*args, b"second")
    assert imgs == other and ma.keys().isdisjoint(mb)
    assert len(ca) == len(cb) == 64 and all(len(v["arms"]) == 5 for v in ma.values())
    assert all(
        {"arms", "stop", "target", "options", "id_source"}.isdisjoint(c)
        for c in ca + cb
    )
