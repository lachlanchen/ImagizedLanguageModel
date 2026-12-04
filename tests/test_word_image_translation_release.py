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
