from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import math
import pickle

from PIL import Image
import numpy as np
import pytest

from ilm.visual_lm import duan_writer as w, duan_page as page
from scripts import run_duan_glyph_writer as run, write_duan_glyph as cli


def glyph(n):
    raw = bytes([0] * (1024 - n) + [n] * n)
    return sha256(raw).hexdigest(), raw


def training():
    p = dict(glyph(n) for n in range(1, 8))
    a, b, c, d, e, f, g = p
    links = [((a,), (c, d)), ((b,), (e, f)), ((a,), (c, d)), ((g,), (e,))]
    return w.GlyphWriter(links, p), p, links


def test_distribution_backoff_and_local_against_direct_counts():
    writer, p, links = training()
    a, b, c, d, e, f, g = p
    n = len(writer.keys)
    index = writer.index
    for lemma in ((a,), (a, b), ("unknown",), None):
        pol = writer.policy(lemma)
        loc = {writer.lemmata[i] for i in pol.neighbours}
        for ctx in (
            (w.START, w.START),
            (w.START, index[c]),
            (index[c], index[d]),
            (w.UNKNOWN, w.UNKNOWN),
        ):
            candidates = list(range(-1, n))
            globalnotes = [[index[k] for k in note] for _, note in links]
            localnotes = [
                [index[k] for k in note] for clause, note in links if clause in loc
            ]

            def counts(notes, order):
                values = Counter()
                for note in notes:
                    seq = [w.START, w.START] + note + [w.EOS]
                    for j in range(2, len(seq)):
                        if not order or tuple(seq[j - order : j]) == ctx[-order:]:
                            values[seq[j]] += 1
                return values

            counts0 = counts(globalnotes, 0)
            expected = {
                k: (counts0[k] + 1) / (sum(counts0.values()) + len(candidates))
                for k in candidates
            }
            for order in (1, 2):
                co = counts(globalnotes, order)
                expected = {
                    k: (co[k] + 8 * v) / (sum(co.values()) + 8)
                    for k, v in expected.items()
                }
            if loc:
                co = next(v for order in (2, 1, 0) if (v := counts(localnotes, order)))
                expected = {
                    k: (co[k] + 16 * v) / (sum(co.values()) + 16)
                    for k, v in expected.items()
                }
            parts = pol.components(*ctx)
            np.testing.assert_allclose(
                [pol.discrete(parts, k) for k in candidates], list(expected.values())
            )
            assert sum(expected.values()) == pytest.approx(1)
            assert pol.best(*ctx) == min(candidates, key=lambda k: (-expected[k], k))
    assert writer.policy(("unknown",)).generate() == writer.policy().generate()


def test_physical_escape_and_conditional_eos():
    writer, p, links = training()
    k, raw = glyph(9)
    notes = Counter(x for _, n in links for x in n)
    hist = Counter()
    for key, freq in notes.items():
        hist.update({v: c * freq for v, c in Counter(p[key]).items()})

    def model(x):
        return 0.95 * hist[x] / hist.total() + 0.05 / 256

    def product(blob):
        return math.prod(model(x) ** c for x, c in Counter(blob).items())

    z = (
        1
        - product(bytes(1024))
        - sum(product(writer.palette[key]) for key in writer.keys)
    )
    bits = (
        -sum(c * math.log2(model(x)) for x, c in Counter(raw).items())
        - math.log2(w.ESCAPE)
        + math.log2(z)
    )
    assert writer.unseen_bits(raw) == pytest.approx(bits)
    p[k] = raw
    sc = writer.policy().score([k, writer.keys[0], k], p)
    assert sc["counts"] == {"unseen": 2, "eos": 1, "seen": 1}
    assert sc["bits"]["unseen"] == pytest.approx(2 * bits)


def test_motor_stops_cap_png_and_restore(tmp_path):
    writer, p, links = training()
    a, b, *_ = p
    path = tmp_path / "w.pkl"
    path.write_bytes(pickle.dumps(writer))
    result, record = cli.write(cli.restore(path), page.pack_reply([a], p))
    assert record["stop"] == "eos" and record["sequence"] == list(links[0][1])
    assert page.read_note(Image.open(BytesIO(cli.png(result))))[0] == tuple(
        record["sequence"]
    )
    image = page.pack_reply([a], p)
    pol = writer.policy()
    pol.best = lambda a, b: w.EOS
    writer.policy = lambda *args: pol
    blank, rec = cli.write(writer, image)
    assert (
        blank.size == (32, 32)
        and blank.getextrema() == (255, 255)
        and rec["stop"] == "eos"
    )
    pol.best = lambda a, b: 0
    assert pol.generate() == ([writer.keys[0]] * 256, "cap")


def test_isolated_source_prefix_and_blind_sample(tmp_path):
    path = tmp_path / "s.gz"
    with gzip.open(path, "wb") as f:
        f.write(
            b'{"id":"r","char":"h","clauses":[[0],[1]],"clause_ordinals":[0,1],"notes":INVALID BLIND GOLD}\n'
        )
    assert list(run.held_prefixes(path)) == [
        dict(id="r", char="h", clauses=[[0], [1]], clause_ordinals=[0, 1])
    ]
    cases = [dict(id=str(i), headword=str(i // 2)) for i in range(60)]
    selected = run.sample_ids(cases)
    assert len(selected) == len({int(i) // 2 for i in selected}) == 24
    assert selected == run.sample_ids(cases[::-1])


def test_generate_every_clause_with_exchanged_donor(tmp_path, monkeypatch):
    writer, p, _ = training()
    a, b, *_ = p
    rows = [
        dict(
            id=str(i),
            headword="h",
            entry_id="entry",
            index=i,
            ordinal=i,
            keys=(k,),
            donor_id=str(1 - i),
        )
        for i, k in enumerate((a, b))
    ]
    monkeypatch.setattr(run, "held_sources", lambda: (rows, p))
    model = tmp_path / "fit/writer.pkl"
    model.parent.mkdir()
    (model.parent / "fit.json").write_text("{}")
    monkeypatch.setattr(run, "MODEL", model)
    run.generate(tmp_path, writer, dict(model_sha256="fixture"), {})
    import json
    from zipfile import ZipFile

    e = json.loads((tmp_path / "emissions.json").read_bytes())
    with ZipFile(tmp_path / "pixels.zip") as z:
        for i, r in enumerate(e["cases"]):
            assert r["arms"]["exchanged"] == e["cases"][1 - i]["arms"]["local"]
            assert r["arms"]["global"] == e["cases"][1 - i]["arms"]["global"]
            for v in r["arms"].values():
                assert sha256(z.read(v["png"] + ".png")).hexdigest() == v["png"]
    assert len(e["cases"]) == 2


def test_tally_keeps_duplicate_panels_and_missing_references():
    from scripts import tally_duan_glyph_reading as tally

    sample = ["x", "y"]
    cases, cards, verdicts, keys = [], [], [], {}
    for source in sample:
        arms = {arm: {"png": "same-output"} for arm in run.ARMS}
        cases.append(dict(id=source, source=source, arms=arms))
        for arm in run.ARMS:
            id_ = source + arm
            cards.append(
                dict(
                    id=id_,
                    lemma_png=source + ".png",
                    answer_png="same-output.png",
                    authentic_notes=[{"image": "fixture.png"}] if source == "x" else [],
                )
            )
            keys[id_] = dict(id=source, arm=arm)
            verdicts.append(
                dict(
                    id=id_,
                    reason="A synthetic vote.",
                    **{f: f == "complete" and arm == "local" for f in tally.FIELDS},
                )
            )
    ballot = dict(reviewer="fixture", prior_exposure="fixture", ballots=verdicts)
    emission = dict(cases=cases, blind_sample=sample)
    result = tally.tally(dict(cards=cards), dict(mapping=keys), ballot, emission)
    assert result["cards"] == 6 and result["distinct_sources"] == 2
    assert (
        result["attached"]["local"]["complete"]
        == result["unattached"]["local"]["complete"]
        == 1
    )
    assert result["same_source_and_output_repeated_groups"] == 2
    assert result["repeated_groups_with_disagreement"]["complete"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        tally.tally(
            dict(cards=cards),
            dict(mapping=keys),
            ballot | {"ballots": verdicts[:-1]},
            emission,
        )


def test_score_rejects_changed_freeze_before_source_access(tmp_path, monkeypatch):
    from scripts import score_duan_glyph_writer as score

    (tmp_path / "freeze.json").write_bytes(b"fixture")
    monkeypatch.setattr(score, "GEN", tmp_path)
    monkeypatch.setattr(
        run, "pins", lambda: pytest.fail("authenticated source access too soon")
    )
    with pytest.raises(ValueError, match="Unauthenticated"):
        score.verified("0" * 64)
