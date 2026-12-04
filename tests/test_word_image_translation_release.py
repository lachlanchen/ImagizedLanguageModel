"""Coverage of the public word-image release and its irreversible native decisions."""

from copy import deepcopy
from hashlib import sha256
import json
import sqlite3
from zipfile import ZipFile

from PIL import Image
import pytest

from scripts import freeze_word_image_translation as release
from scripts.write_visual_usage import png

DARK = sha256(bytes([255]) * 1024).hexdigest()
RUNS = ((), (DARK,))


def answer(words, gaps, passes=4):
    cells = []
    end = "no_eos"
    for word, gap in zip(words, gaps):
        cells.extend([255] * gap)
        cells.extend([0] * int(word != 0))
        if len(cells) > 192:
            cells = cells[:192]
            end = "cap"
            break
        if word == 0:
            end = "eos"
            break
    im = Image.new("L", (32 * len(cells) or 1, 32), 255)
    for i, v in enumerate(cells):
        im.paste(v, (32 * i, 0, 32 * (i + 1), 32))
    n = len(words)
    active = [True] * n
    trace = []
    for step in range(1, passes + 1):
        ix = [i for i, on in enumerate(active) if on]
        commit = ix[: len(ix) - (passes - step) * n // passes]
        trace.append(
            dict(
                active=active.copy(),
                word_ids=words.copy(),
                gaps=gaps.copy(),
                confidence=[-1.0] * n,
                commits=commit,
                **{"pass": step},
            )
        )
        for i in commit:
            active[i] = False
    return dict(
        word_ids=words,
        gaps=gaps,
        trace=trace,
        predicted_words=n - 1,
        passes=passes,
        png=png(im),
        stop=end,
        length=len(cells),
    )


@pytest.mark.parametrize(
    "words,gaps,stop,length",
    [
        ([0, 1], [0, 0], "eos", 0),
        ([1, 0, 1], [1, 1, 1], "eos", 3),
        ([1, 1], [0, 0], "no_eos", 2),
        ([1, 0], [191, 0], "eos", 192),
        ([1, 0], [192, 0], "cap", 192),
    ],
)
def test_visible_readout(words, gaps, stop, length):
    a = answer(words, gaps)
    assert (a["stop"], a["length"]) == (stop, length)
    release.verify_word_answer(a, RUNS)


def test_changed_committed_word_and_false_confidence_order():
    a = answer([1, 1, 0], [0, 1, 0])
    b = deepcopy(a)
    b["trace"][1]["word_ids"][0] = 0
    with pytest.raises(ValueError, match="committed"):
        release.verify_word_answer(b, RUNS)
    b = deepcopy(a)
    b["trace"][0]["commits"] = [1]
    with pytest.raises(ValueError, match="confidence"):
        release.verify_word_answer(b, RUNS)


def test_free_and_strict_scores_stay_separate():
    class Model:
        def score_conditioned(self, state, target):
            return dict(
                score=-3.0,
                log_score=-15.0,
                events=5,
                fully_addressed=state,
                length_supported=True,
                within_cap=True,
            )

    assert release.score(Model(), False, None)["strict_score"] is None
    assert release.score(Model(), True, None)["strict_score"] == -3.0
    assert release.score(Model(), False, None)["score"] == -3.0


def test_checksummed_restart_and_domain_exchange(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "create table images(cohort,sha,raw,primary key(cohort,sha)); create table rows(cohort,id,fingerprint,payload,primary key(cohort,id));"
    )
    sink = release.Packet(conn, "external")
    rows = []
    for i in range(4):
        key = str(i)

        def make():
            a = release.encode_answer(sink, answer([1, 0], [i, 0], passes=1))
            return dict(id=key, domain=str(i // 2), arms={"four_step": a})

        rows.append(sink.once(key, [key], make))
        assert sink.once(key, [key], None) == rows[-1]
        with pytest.raises(ValueError, match="Source changed"):
            sink.once(key, ["other"], None)
    release.bind_exchange(rows)
    assert [r["arms"]["exchanged"]["donor_id"] for r in rows] == ["1", "0", "3", "2"]
    sink.finish(tmp_path, "", rows)
    with ZipFile(tmp_path / "pixels.zip") as z:
        assert len(z.namelist()) == 4
        assert all(sha256(z.read(n)).hexdigest() + ".png" == n for n in z.namelist())
    assert json.loads((tmp_path / "emissions.json").read_bytes())["cases"] == rows
    conn.close()


def test_six_arm_native_comparison_and_both_paired_score_channels(tmp_path):
    from types import SimpleNamespace
    from scripts.write_visual_usage import native

    conn = sqlite3.connect(":memory:")
    conn.execute("create table images(cohort,sha,raw,primary key(cohort,sha))")
    store = release.Packet(conn, "cohort")
    pngs = [answer([1, 0], [i, 0], passes=1)["png"] for i in range(5)]
    images = {sha256(p).hexdigest(): p for p in pngs}
    head, e1, e2, c1, c2 = images

    class Canvas:
        runs = RUNS

        def __init__(self, control):
            self.control = control

        def condition(self, source):
            return len(native(source)[0])

        def generate_conditioned(self, state, passes):
            return answer([1, 0], [self.control, 0], passes)

        def generate(self, source, passes):
            return self.generate_conditioned(self.condition(source), passes)

        def score_conditioned(self, state, target):
            value = -0.05 * (self.control + state + len(target))
            return dict(
                score=value,
                log_score=value * 5,
                events=5,
                fully_addressed=self.control == 0,
                length_supported=True,
                within_cap=True,
            )

    rt, permuted = Canvas(0), Canvas(1)
    src = SimpleNamespace(id="a", domain="Tatoeba", component="one", png=pngs[0])
    block = SimpleNamespace(generate=lambda source: answer([1, 0], [2, 0], 1))
    old = SimpleNamespace(condition=lambda s: s, free=lambda s: (pngs[3], "eos", 4))
    row = release.fresh_row(src, store, rt, permuted, block, old)
    assert set(row["arms"]) == {
        "four_step",
        "one_step",
        "permuted_ink",
        "ordered",
        "genuine_free",
    }
    assert row["arms"]["four_step"]["png"] != row["arms"]["permuted_ink"]["png"]
    page = dict(
        id="a",
        head=head,
        examples=[dict(id="x", png=e1), dict(id="y", png=e2)],
        candidates=[dict(id="s", png=c1), dict(id="t", png=c2)],
    )
    result = release.sense_row(page, store, rt, permuted, images.__getitem__)
    assert len(result["head_permuted_scores"]) == 2
    for ex in result["examples"]:
        assert ex["free"]["passes"] == 4 and ex["one_step"]["passes"] == 1
        assert ex["permuted_ink"]["passes"] == 4
        assert ex["permuted_scores"][0]["strict_score"] is None
        assert ex["scores"][0]["strict_score"] == ex["scores"][0]["score"]
    conn.close()
