from scripts import assess_visual_dictionary_writer as study


def test_both_source_members_remain_distinct_and_cap_cannot_earn_stopped_credit():
    pixels = {"ink": ("glyph",), "empty": ()}
    panel = [{"id": "head", "examples": []}]
    votes = {}
    for side in range(2):
        item = {"id": str(side), "arms": {}}
        panel[0]["examples"].append(item)
        for arm in study.ARMS:
            item["arms"][arm] = {"png": "ink", "length": 1, "stop": "eos", "verbatim_train": False}
            votes["head", str(side), arm] = {
                "id": f"{side}-{arm}",
                "fidelity": "supported" if arm == "broad" else "possible",
                "specific": "yes",
                "complete": "yes",
                "grammatical": "yes",
                "unsupported": "no",
                "partial_cue": "yes",
                "ambiguous": "no",
            }
    panel[0]["examples"][1]["arms"]["broad"]["stop"] = "cap"
    banks = {"broad": {("glyph",)}}
    result, rows = study.semantic(panel, votes, pixels, banks)
    assert result["passed"] and len(rows) == 10
    assert result["arms"]["broad"]["whole"] == 1 and result["arms"]["broad"]["both"] == 0
    assert result["arms"]["broad"]["counts"]["visible_whole"] == 2
    assert result["arms"]["broad"]["counts"]["whole_outside_arm"] == 1
    assert result["arms"]["broad"]["counts"]["whole_outside_broad"] == 0
    assert result["specimens"]["first_gain_vs_retrieval"] == {"head_id": "head", "example_id": "0"}
    assert result["specimens"]["first_loss_vs_retrieval"] is None
    votes["head", "1", "exchanged"]["fidelity"] = "supported"
    result, _ = study.semantic(panel, votes, pixels, banks)
    assert (
        result["paired"]["exchanged"]["usage_gains"]
        == result["paired"]["exchanged"]["usage_losses"]
        == 1
    )
    assert not result["passed"]


def test_training_universes_include_shared_usage_and_separate_dictionary_breadth(monkeypatch):
    monkeypatch.setattr(study.planner, "pin", lambda *args: None)
    chars = {"a": "aa", "b": "bb"}
    metadata = {
        "extra_sha256": study.EXTRA,
        "original_files": {p.name: "" for p in (study.lexicon.CHARS, study.lexicon.OLD)},
    }
    monkeypatch.setattr(study.audit, "read", lambda p: metadata if p == study.lexicon.PREP else chars)
    monkeypatch.setattr(study.data, "train", lambda: [{"gloss": ("usage",)}])
    monkeypatch.setattr(study.lexicon, "old_rows", lambda: ({"gloss": "a"} for _ in range(27583)))
    monkeypatch.setattr(study.lexicon, "read_rows", lambda p: ({"gloss": "b"} for _ in range(130590)))
    result = study.inventories({("aa",), ("bb",), ("usage",), ("unseen",)})
    assert result["usage"] == {("usage",)}
    assert result["repeated"] == {("aa",), ("usage",)}
    assert result["broad"] == {("aa",), ("bb",), ("usage",)}
