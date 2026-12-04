from scripts import prepare_tla_glossary_echo as p
from scripts import score_tla_glossary_echo as s


def test_nesting_casefold_and_literal_words():
    assert p.outside("A[Gott (sein)]B{C}D").split() == ["A", "B", "D"]
    assert p.outside("[Wort) falsch") is None
    assert p.runs("Straße – Ähre und A\u0308hre!") == ["strasse", "ähre", "und", "ähre"]
    assert s.positions("Der König, Königreich/könig")["könig"] == [1, 3]


def test_global_exclusion_and_repeated_changed_positions():
    item = dict(
        id="fixture", source="png", component="f", row=0, corpus="c", split="dev"
    )
    words = []
    for n, (c, f) in enumerate(
        [(["Gold, Korn (Ernte)"], ["König"]), (["Gold"], []), ([], ["Korn"])]
    ):
        words.append(
            dict(
                position=n,
                word=n,
                start=n,
                end=n + 1,
                form_sha256="z",
                context_wording=c,
                focal_wording=f,
            )
        )
    r = p.inventory(item, {"words": words}, p.stop_words())
    assert [(u["side"], u["word"], u["changed_positions"]) for u in r["units"]] == [
        ("context", "gold", [1, 2]),
        ("focal", "könig", [1]),
    ]
    ans = {a: dict(text="", png="p", stop="eos") for a in s.ARMS}
    ans["context"].update(text="Gold, Gold!", stop="cap")
    ans["focal"].update(text="König")
    joined = s.join_one(
        r,
        ans,
        [
            dict(id="old", target_text="Der Herr [Gold]."),
            dict(id="other", target_text="Könige"),
        ],
    )
    result, examples = s.summarize([joined])
    assert joined["units"][0]["hits"]["context"] == [0, 1]
    assert (
        joined["units"][0]["attested"]
        and not joined["units"][0]["attested_outside_brackets"]
    )
    assert result["all"]["by_cue_side"]["either"]["all"]["paired"] == dict(
        gain=1, loss=1, both=0, neither=0
    )
    assert (
        examples["attested_gain"]["word"] == "gold"
        and examples["absent_loss"]["word"] == "könig"
    )
    assert (
        result["all"]["arms"]["context"]["stops"]["cap"] == 1
        and result["all"]["arms"]["none"]["empty"] == 1
    )


def test_zero_unit_rows_stay():
    r = {
        "id": "fixture",
        "component": "c",
        "split": "test",
        "source": "x",
        "changed_positions": [{"position": 1}],
        "units": [],
    }
    ans = {arm: dict(text="", stop="failed", png="white") for arm in s.ARMS}
    rows, examples = s.summarize(
        [s.join_one(r, ans, [dict(id="a", target_text="anderes")])]
    )
    assert rows["test"]["sources"] == 1 and rows["test"]["sources_with_units"] == 0
    assert rows["test"]["by_cue_side"]["either"]["all"][
        "delta_fraction"
    ] is None and all(v is None for v in examples.values())
