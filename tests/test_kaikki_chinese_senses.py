from collections import Counter

from scripts.etym import prepare_kaikki_chinese_senses as corpus


def test_registered_split_and_variant_families():
    f = corpus.Families()
    for a, b in [("門", "门"), ("閂", "闩"), ("閂", "門")]:
        f.connect(a, b)
    assert len({f.root(ch) for ch in "閂闩門门"}) == 1
    assert corpus.simple(["紅門", "红门"]) == {"紅門": "红门", "红门": "红门"}
    assert (
        list(corpus.aliases({"forms": [{"form": "甲", "tags": ["alternative"]}]})) == []
    )
    assert list(
        corpus.aliases(
            {
                "senses": [
                    {"alt_of": [{"word": "門"}], "glosses": ["simplified form of 門"]}
                ]
            }
        )
    ) == ["門"]


def test_real_spacing_and_duplicate_ink():
    keys, bank, _ = corpus.charset_bank("门 門Aa")
    raw = corpus.encode("Aa 門", keys)
    im = corpus.strip(raw, bank)
    assert im.size == (128, 32)
    assert corpus.read_strip(im) == raw
    assert im.crop((64, 0, 96, 32)).getextrema() == (255, 255)
    assert corpus.signature("Aa", corpus.signatures({"A": "same", "a": "same"})) == "AA"


def test_license_language_and_gloss_chain():
    assert corpus.credit({"ref": "external reference"})
    assert corpus.definition({"glosses": ["broad", "precise"]}) == "precise"
    assert corpus.definition({"glosses": ["entry"], "form_of": [{"word": "A"}]}) == ""
    assert corpus.definition({"glosses": ["字"]}) == ""
    for prohibited in ("門 door", "門 ㄧ", "(door 门)"):
        assert not corpus.EXAMPLE.fullmatch(prohibited)


def test_collision_removal_and_ambiguous_simplified_examples():
    # Both split leakage and an opposing attachment remove every affected row.
    families = {}
    for i in range(100):
        fam = str(i)
        families[corpus.split(fam)] = fam
    rows = [
        ("大", "大門", "large", "train"),
        ("門", "大门", "door", "dev"),
        ("大", "很大", "large", "train"),
        ("大", "很大", "big", "train"),
        ("大", "不大", "small", "train"),
        ("大", "不大", "small", "train"),
    ]
    links = [
        corpus.Link(h, e, g, None, (i, 0, 0), families[s])
        for i, (h, e, g, s) in enumerate(rows)
    ]
    reps = {c: c for row in rows for val in row[:3] for c in val}
    stats = Counter()
    keep = corpus.resolve(links, reps, {"大": "大", "門": "门"}, stats)
    assert [r[0].loc for r in keep] == [(4, 0, 0)]
    assert stats == {
        "cross_split_example_removed": 2,
        "family_conflicting_gloss_removed": 2,
        "same_head_duplicate_ink": 1,
    }


def test_panel_orders_and_attachments():
    rows = []
    for i, (example, gloss) in enumerate(
        [("很大", "large"), ("大人", "grown-up"), ("大地", "earth")]
    ):
        x = corpus.Link("大", example, gloss, None, (4, 0, i), "大")
        rows.append((x, "大", example, gloss, example))
    cases, gold, n, nf = corpus.panel(rows)
    assert corpus.panel(rows[::-1]) == (cases, gold, n, nf)
    assert (n, nf) == (1, 1)
    assert set(gold[0]["targets"]) == {0, 1}
    assert not {"targets", "locators", "translation"} & cases[0].keys()
    for e, i, loc in zip(
        cases[0]["examples"], gold[0]["targets"], gold[0]["locators"], strict=True
    ):
        x = rows[loc[-1]][0]
        assert (e["text"], cases[0]["candidates"][i]["text"]) == (x.example, x.gloss)
