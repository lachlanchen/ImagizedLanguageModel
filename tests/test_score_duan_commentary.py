"""The scorer fixtures use constructed ink and metadata only."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from ilm.visual_lm import duan_page as raster
from scripts import score_duan_commentary as score


class Bank:
    def __init__(self):
        self.palette = {}
        for i in range(4):
            ink = bytes([0] * i + [255] + [0] * (1023 - i))
            self.palette[sha256(ink).hexdigest()] = ink
        a, b, c, d = self.palette
        self.clauses = ((a, b), (c,))
        self.queries = ((a, b), (a, d), (c,))
        self.targets = [0, 0, 1]

    def load_palette(self):
        return self.palette

    def inputs(self, split):
        if split == "test":
            yield dict(
                id="entry",
                char="R",
                clauses=self.clauses,
                notes=[dict(id=str(i), query=q) for i, q in enumerate(self.queries)],
            )

    def references(self, split):
        if split == "test":
            yield dict(
                id="entry",
                char="R",
                notes=[
                    dict(
                        id=str(i),
                        target=t,
                        literal=score.contiguous(self.clauses[t], self.queries[i]),
                    )
                    for i, t in enumerate(self.targets)
                ],
            )


def infer(bank, page, note, arm):
    clauses, pal = raster.read_page(page)
    q, _ = raster.read_note(note)
    if arm == "learned":
        index = 1 if q == bank.queries[1] else 0
    else:
        index = 0 if arm == "first" else score.lexical_choice(tuple(q), tuple(clauses))
    return index, raster.pack_reply(clauses[index], pal)


def frozen(bank, spare=False):
    buf = BytesIO()
    cases = []
    page = raster.pack_page(bank.clauses, bank.palette)
    with ZipFile(buf, "w") as z:
        seen = set()

        def img(im):
            b = score.png_bytes(im)
            h = sha256(b).hexdigest()
            name = h + ".png"
            if name not in seen:
                seen.add(name)
                z.writestr(name, b)
            return dict(member=name, sha256=h)

        for i, q in enumerate(bank.queries):
            note = raster.pack_note(q, bank.palette)
            arms = {}
            for arm in score.STORED:
                ix, im = infer(bank, page, note, arm)
                arms[arm] = dict(index=ix, png=img(im))
            cases.append(
                dict(
                    id=str(i),
                    entry_id="entry",
                    headword="R",
                    split="test",
                    page_png=img(page),
                    note_png=img(note),
                    arms=arms,
                )
            )
        if spare:
            z.writestr("unreferenced.png", score.png_bytes(page))
    return cases, buf


def verify(bank, cases, buf):
    with ZipFile(buf) as z:
        return score.verify_sources(bank, raster, bank, infer, cases, score.Archive(z))


def test_reused_png_and_different_target_exchange():
    bank = Bank()
    rows = score.join_references(verify(bank, *frozen(bank)), bank)
    assert [r["exchanged_note_id"] for r in rows] == ["2", "2", "0"]
    assert [r["literal"] for r in rows] == [True, False, True]
    assert sum(r["correct"]["lexical"] for r in rows) == 3
    assert sum(r["correct"]["learned"] for r in rows) == 1
    assert score.selected(rows)["first_loss"]["id"] == "1"
    for row in rows:
        donor = next(r for r in rows if row["exchanged_note_id"] == r["id"])
        assert row["arms"]["exchanged"] == donor["arms"]["learned"]


@pytest.mark.parametrize("defect", ["order", "index", "hash", "spare", "missing"])
def test_reject_archive_or_population_defect(defect):
    bank = Bank()
    cases, buf = frozen(bank, spare=defect == "spare")
    if defect == "order":
        cases.reverse()
    elif defect == "index":
        cases[0]["arms"]["first"]["index"] = 1
    elif defect == "hash":
        cases[0]["arms"]["learned"]["png"]["sha256"] = "f" * 64
    elif defect == "missing":
        cases.pop()
    with pytest.raises(ValueError):
        verify(bank, cases, buf)


def test_paired_headword_bootstrap_resamples_groups_and_excludes_demo():
    rows = []
    for i, (h, win, split) in enumerate(
        [("A", True, "test")] * 3 + [("B", False, "test"), ("X", True, "demo")]
    ):
        rows.append(
            dict(
                id=str(i),
                headword=h,
                split=split,
                entry_id=h,
                literal=True,
                target_length=2,
                correct=dict(
                    learned=win, lexical=not win, first=False, exchanged=False
                ),
            )
        )
    result = score.assessment(rows, draws=1000)
    assert result["test"]["arms"]["learned"]["note_accuracy"] == 0.75
    assert result["test"]["arms"]["learned"]["headword_macro"] == 0.5
    assert result["headword_paired"]["learned_minus_lexical"] == 0.0
    assert result["headword_paired"]["bootstrap95"] == [-1.0, 1.0]
    assert result["headword_paired"]["nonliteral_learned_minus_lexical"] is None
    assert result["criteria"]["nonliteral_advantage_positive"] is False
    assert result["test"]["learned_paired"]["lexical"] == dict(
        both=0, gains=3, losses=1, neither=0
    )


def test_wrong_freeze_rejected_before_any_bank_or_code_access(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "WORK", tmp_path)
    (tmp_path / "freeze.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Wrong owner-supplied"):
        score.authenticate("0" * 64)
