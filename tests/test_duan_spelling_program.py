from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import pickle
from zipfile import ZipFile

from PIL import Image
import pytest

from ilm.visual_lm import duan_page as page, duan_spelling_program as motor
from scripts import run_duan_program as run, write_duan_program as cli
from scripts.write_duan_glyph import png


def tiles():
    blobs = [bytes([i] + [0] * 1023) for i in range(1, 12)]
    return {sha256(b).hexdigest(): b for b in blobs}


def make_model():
    palette = tiles()
    a, b, c, d, e, f, g, h, *_ = palette
    links = [
        ((a,), (c, d), (c, d, e)),
        ((a,), (f, d), (f, d, e)),
        ((a, b), (c, d), (c, d, e, c, d)),
        ((b,), (d, h), (d, h, g)),
        ((b,), (), (e,)),
        ((b,), (d, h), (e,)),
    ]
    return motor.ProgramWriter(links, palette), links, palette


def test_induction_all_occurrences_literal_and_nonoverlap():
    assert motor.induce(("a", "a", "a", "a", "a"), ("a", "a")) == (None, None, "a")
    assert motor.induce(("q", "a", "b", "c", "a", "b"), ("a", "b")) == (
        "q",
        None,
        "c",
        None,
    )
    assert motor.induce(("a", "b"), ()) == ("a", "b")
    assert motor.induce(("a", "b"), ("b", "a")) == ("a", "b")
    with pytest.raises(ValueError):
        motor.induce(("a",), ("b",))


def test_conditional_selection_against_every_exact_program_probability():
    w, links, p = make_model()
    a, b, c, d, e, f, g, h, u, v, *_ = p
    for lemma in ((a,), (a, b), (b,), (u,)):
        near = w.neighbours(lemma)
        for field in ((c, d), (d, h), (u, v), ()):
            lc = Counter()
            fc = Counter()
            prior = Counter()
            for clause, pair, note in links:
                ix = w.programs.index(motor.induce(note, pair))
                prior[ix] += 1
                if w.lemmata.index(clause) in near:
                    lc[ix] += 1
                if field and pair and field[1] == pair[1]:
                    fc[ix] += 1
            for rule in ("global", "lemma_only", "learned"):
                weights = {}
                for ix in range(len(w.programs)):
                    G = Fraction(prior[ix], prior.total())
                    L = (lc[ix] + 4 * G) / (lc.total() + 4)
                    F = (fc[ix] + 16 * L) / (fc.total() + 16)
                    weights[ix] = dict(global_=G, lemma_only=L, learned=(L + F) / 2)[
                        "global_" if rule == "global" else rule
                    ]
                actual, num, den = w.select(lemma, field, rule)
                assert sum(weights.values()) == 1
                assert actual == max(weights, key=weights.__getitem__)
                assert Fraction(num, den) == weights[actual]


def test_external_novel_tiles_and_fallback_restored_cli(tmp_path):
    w, links, p = make_model()
    a, b, c, d, e, f, g, h, new1, new2, _ = p
    path = tmp_path / "state"
    path.write_bytes(pickle.dumps(w))
    w = cli.restore(path)
    lemma = page.pack_reply((a,), p)
    field = page.pack_reply((c, d), p)
    swap = page.pack_reply((new1, new2), p)
    assert new1 not in w.palette
    out, v = cli.write(w, lemma, field)
    assert tuple(v["sequence"]) == (c, d, e)
    out2, v2 = cli.write(w, lemma, field, "slot_swap", swap)
    assert v2["program_index"] == v["program_index"] and v2["slot_positions"] == [0]
    assert page.read_note(out2)[0] == (new1, new2, e)
    assert v2["stop"] == "program_end" and v2["field_mode"] == "copied"
    blank = Image.new("L", (32, 32), 255)
    _, v3 = cli.write(w, lemma, field, "slot_swap", blank)
    assert v3["sequence"] == v["sequence"] and v3["field_mode"] == "fallback"
    assert cli.field_keys(blank) == ((), {})
    with pytest.raises(ValueError):
        cli.field_keys(Image.new("L", (64, 32), 255))
    with pytest.raises(ValueError):
        cli.write(w, lemma, field, "slot_swap")
    assert (
        cli.write(w, lemma, field, "exchanged", swap)[1]
        == cli.write(w, lemma, swap, "learned")[1]
    )


def test_six_arm_archive_uses_native_source_images(tmp_path, monkeypatch):
    from ilm.visual_lm.duan_writer import GlyphWriter

    w, links, p = make_model()
    a, b, c, d, e, f, g, h, *_ = p
    prior = GlyphWriter([(cl, n) for cl, _, n in links], p)
    fields = [(c, d), (d, h)]
    rows = []
    seen = set()
    with ZipFile(tmp_path / "fields.zip", "w") as z:
        hashes = [
            run.native.store_png(z, seen, png(page.pack_reply(pair, p)))
            for pair in fields
        ]
    for i in range(2):
        rows.append(
            dict(
                id=f"{i}/clause/0",
                entry_id=str(i),
                index=0,
                ordinal=0,
                headword=str(i),
                keys=((a,), (b,))[i],
                field=fields[i],
                field_status="available",
                field_png=hashes[i],
                exchanged_field=fields[1 - i],
                exchanged_status="available",
                exchanged_png=hashes[1 - i],
                donor_headword=str(1 - i),
            )
        )
    monkeypatch.setattr(run.fields, "PUBLIC", tmp_path)
    monkeypatch.setattr(run, "MODEL", tmp_path / "state")
    (tmp_path / "fit.json").write_text("{}")
    em = run.emit(
        tmp_path,
        w,
        prior,
        rows,
        p,
        dict(model_sha256="fixture", programs_sha256="catalogue", bindings={}),
    )
    with ZipFile(tmp_path / "pixels.zip") as z:
        for i, r in enumerate(em["cases"]):
            assert set(r["arms"]) == set(cli.ARMS)
            assert (
                r["field"] == rows[i]["field_png"]
                and r["exchanged_field"] == rows[1 - i]["field_png"]
            )
            for arm, tr in r["arms"].items():
                raw = z.read(tr["png"] + ".png")
                assert sha256(raw).hexdigest() == tr["png"]
                assert page.read_note(Image.open(BytesIO(raw)))[0] == tuple(
                    tr["sequence"]
                )
                assert (tr["stop"] == "program_end") == (arm != "prior")
