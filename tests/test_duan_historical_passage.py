from dataclasses import replace
from hashlib import sha256
import pickle

import pytest

from ilm.visual_lm import duan_historical_passage as m, duan_page as p
from scripts import (
    run_historical_passage_writer as run,
    write_historical_passage as cli,
)
from scripts.etym import duan_passage_lines as lines, duan_historical_evidence as hist
from scripts.write_duan_glyph import png


@pytest.fixture()
def fixture():
    tiles = [bytes([n] * 4 + [0] * 1020) for n in range(1, 22)]
    palette = {p.tile_key(b): b for b in tiles}
    head, mark, particle, *v = palette
    quote = tuple(v[:6])
    units = (m.Unit(tuple(v[7:10])), m.Unit(quote))
    examples = []
    for i in range(3):
        h = (v[10 + i],)
        note = h + quote + (particle,)
        examples.append(
            m.Example(
                str(i),
                str(i),
                h,
                (v[-1],),
                note,
                units,
                ((1, quote),),
                ((), ((0, quote),)),
            )
        )
    writer = m.PassageWriter(examples, {particle}, palette, (mark,))
    return writer, units, examples[0].head, (v[-1],), palette, mark, particle


def test_paired_fit_witness_frame_and_attribution(fixture):
    w, units, head, lemma, pal, mark, particle = fixture
    assert w.receipt["counts"]["witness_links"] == 3
    assert w.receipt["preference_pairs"] == 3
    assert w.receipt["admitted_nonbare"] == 1
    restored = pickle.loads(pickle.dumps(w))
    got, t = restored.write(head, lemma, units, "learned")
    assert got == head + units[1].keys + (particle,)
    assert t["interval"] == [1, 2]
    assert restored.write(head, lemma, units, "quote_only")[0] == units[1].keys
    assert restored.write((mark,), lemma, units, "learned")[1]["attribution_guard"]
    assert restored.write((mark,), lemma, units, "learned")[0] == units[1].keys
    assert restored.write(head, lemma, units, "bm25")[0] == units[0].keys
    assert restored.write(head, lemma, (), "exchanged")[0] == ()


def test_eligibility_and_bounds(fixture):
    w, us, h, lemma, pal, _, _ = fixture
    run5 = us[1].keys[:5]
    assert m.alignment(((0, run5),), ((0, run5),), run5) == (0, 0, 0)
    assert m.alignment(((5, run5),), ((2, run5),), lemma) == (5, 2, 5)
    assert m.alignment(((0, run5[:2]), (2, run5[2:])), ((0, run5),), lemma) == (0, 0, 0)
    full = (m.Unit((h[0],) * 256, True), m.Unit(h))
    assert [o.end - o.start for o in m.candidates(full)] == [1, 1]
    seq, t = w.write(h, lemma, full[:1], "learned")
    assert len(seq) == 256 and t["overlong_frame"] and t["bare"]
    assert m.induce_frame((h[0],) * 9 + run5, h, lemma, 9, 5, set()) is None


def test_source_pixels_sidecar_and_white(fixture):
    w, us, h, lemma, pal, _, _ = fixture
    units = (replace(us[0], join_next=True), us[1])
    pic = cli.pack(units, pal)
    assert cli.unpack(pic)[0] == units
    head = p.pack_reply(h, pal)
    lem = p.pack_reply(lemma, pal)
    out, t = cli.write(w, head, lem, pic, "learned")
    assert p.read_note(out)[0] == t["sequence"]
    assert t["pieces"][0]["start"] == 0 and t["pieces"][-1]["end"] == len(t["sequence"])
    raw = png(pic)
    meta = dict(
        edition="source",
        headword="donor",
        id="d",
        page=sha256(raw).hexdigest(),
        units=[
            dict(
                keys=u.keys,
                join_next=u.join_next,
                file="x",
                line=i,
                start=0,
                end=len(u.keys),
                png="abcd",
            )
            for i, u in enumerate(units)
        ],
    )
    assert cli.attribute(t, meta, raw)["id"] == "d"
    with pytest.raises(ValueError):
        cli.attribute(t, meta | {"page": "wrong"}, raw)
    with pytest.raises(ValueError):
        cli.attribute(t, meta | {"units": []}, raw)
    empty, mt = cli.write(w, head, lem, cli.pack((), pal), "exchanged")
    assert empty.size == (32, 32) and empty.getextrema() == (255, 255)
    assert mt["status"] == "no_evidence" and mt["pieces"] == []


def test_edition_scope_and_omissions():
    texts = ["甲。乙。", "<d/>丙。", "丁。", "戊。"]

    def make(line, text, context, start=0, render=True):
        return hist.Unit(
            "x",
            line,
            start,
            start + len(text),
            text,
            context,
            text == context,
            False,
            True,
            tuple(text) if render else None,
        )

    a = make(1, "甲。", texts[0])
    b = make(1, "乙。", texts[0], 2)
    c = make(2, "丙。", "丙。", 4)
    d = make(3, "丁。", "丁。", render=False)
    e = make(4, "戊。", "戊。")

    def read(_, n):
        return texts[n - 1]

    us, _, rs, om = lines.assemble([a, b, c, d, e], read)
    assert [u.keys for u in us] == [tuple("甲。乙。"), tuple("丙。"), tuple("戊。")]
    assert not any(u.join_next for u in us)
    assert rs[0]["text"] == texts[0] and om[0]["reasons"] == ["unrenderable"]
    assert lines.assemble([a], read)[3][0]["reasons"] == ["incomplete_line"]


def test_gate_requires_pixel_and_material_evidence():
    cv = dict(
        counts=dict(native=303, exchanged_native=101),
        heads=dict(native=100),
        training_review_packet_sha256="a",
    )
    rv = dict(
        qualifies=True, packet_sha256="a", counts=dict(positive=dict(material=24))
    )
    assert run.admitted(cv, rv)
    assert not run.admitted(cv, rv | {"counts": {"positive": {"material": 23}}})
    assert not run.admitted(cv, rv | {"packet_sha256": "different"})
    assert not run.admitted(
        cv | {"counts": {"native": 302, "exchanged_native": 101}}, rv
    )
