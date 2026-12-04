"""Structural fixtures for transfer, exclusion, and lossless native German emission."""

from hashlib import sha256
from types import SimpleNamespace

from ilm.visual_lm import tla_analogical_writer as writer
from scripts.train_tla_analogy import build


class Pictures:
    def __init__(self):
        self.palette = {}

    def word(self, text):
        keys = []
        for letter in text:
            tile = bytearray(1024)
            tile[ord(letter)] = 255
            raw = bytes(tile)
            k = sha256(raw).hexdigest()
            self.palette[k] = raw
            keys.append(k)
        return tuple(keys)

    def words(self, string):
        return tuple(self.word(w) for w in string.split(" "))

    def row(self, i, src, tgt, component=None):
        return SimpleNamespace(
            id=i,
            source=self.words(src),
            target=self.words(tgt),
            component=component or i,
        )


def fixture(p):
    return [
        p.row("template", "UU VV WW A", "  Mein  x! "),
        p.row("old", "TT A", "Das x!"),
        p.row("new", "TT B", "Das y?"),
        p.row("h0", "ZZ C", "Der j#"),
        p.row("h1", "ZZ D", "Der k;"),
    ]


def test_exact_transfer_native_replay_and_control(tmp_path):
    p = Pictures()
    w, stats = build(fixture(p), p.palette, tmp_path)
    src = writer.render(p.words("UU VV WW B"), p.palette)
    result = w.predict_all(src)
    expected = p.words("  Mein  y? ")
    genuine = result["edited"]
    assert genuine["training_id"] == "template" and genuine["status"] == "edited"
    assert genuine["trace"]["witness_ids"] == [["old", "new"]]
    assert (
        genuine["trace"]["support"] == 1 and genuine["trace"]["boundary_agreement"] == 0
    )
    assert writer.read_words(genuine["png"]) == expected
    assert genuine["length"] == len("  Mein  y? ") and not genuine["verbatim_train"]
    nearest = result["retrieval"]
    assert nearest["png"] == genuine["base_png"] and nearest["verbatim_train"]
    shuffled = result["shuffled"]
    assert shuffled["trace"]["target_old"] == genuine["trace"]["target_old"]
    assert shuffled["trace"]["replacement"] != genuine["trace"]["replacement"]
    assert stats["admitted_unordered_witness_pairs"] >= 2
    restored = writer.EgyptianWriter.load(tmp_path)
    assert restored.predict_all(src) == result


def test_component_and_tied_edits_fall_back(tmp_path):
    p = Pictures()
    rows = fixture(p)
    rows[1].component = rows[0].component
    query = writer.render(p.words("UU VV WW B"), p.palette)
    w, _ = build(rows, p.palette, tmp_path)
    blocked = w.predict(query)
    assert (
        blocked["status"] == "fallback"
        and blocked["trace"]["reason"] == "no_independent_witness"
    )
    rows[1].component = "old"
    rows += [p.row("old2", "QQ A", "Ein x!"), p.row("new2", "QQ B", "Ein z!")]
    w, _ = build(rows, p.palette, tmp_path)
    tie = w.predict(query)
    assert not tie["changed"] and tie["trace"]["reason"] == "tied_distinct_outputs"


def test_duplicate_exclusion_and_unknown_query(tmp_path):
    p = Pictures()
    rows = [p.row("one", "X", "AA"), p.row("two", "Y", "BB"), p.row("three", "Y", "BB")]
    w, _ = build(rows, p.palette, tmp_path)
    assert w.predict(writer.render(p.words("Y"), p.palette))["training_id"] == "two"
    result = w.predict(writer.render(p.words("Z"), p.palette))
    assert result["retrieval_score"] == 0 and result["training_id"] == "one"
    assert writer.read_words(result["png"]) == p.words("AA")
    assert writer.read_words(writer.render((), {})) == ()
    assert writer.bounds((1, 1, 2), (1, 2)) == (1, 1)


def test_no_witness_from_template_or_query_duplicate(tmp_path):
    p = Pictures()
    rows = fixture(p)
    w, _ = build(rows, p.palette, tmp_path)
    orig = w.rows[0]
    # The orthographically distinct queries are previously observed sources.
    # Row pair old/new is the sole witness and must be excluded here.
    template = w.by_id["old"]
    change, trace = w.choose_edit(template, w.by_id["new"].cells)
    assert change is None and trace["reason"] == "no_independent_witness"
    assert w.template(orig.id)["source"] == rows[0].source
