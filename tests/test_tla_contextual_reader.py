"""Synthetic native strips only. No corpus or evaluation annotations."""

from hashlib import sha256
from io import BytesIO
import json
import math
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from ilm import tla_contextual_reader as model


def tile(letter):
    raw = bytearray(1024)
    raw[ord(letter)] = 255
    return bytes(raw)


def image(text):
    cells = [c for word in text.split(" ") for c in word + " "][:-1]
    out = Image.new("L", (32 * len(cells) or 1, 32), "white")
    for i, c in enumerate(cells):
        if c != " ":
            native = Image.frombytes("L", (32, 32), tile(c)).point(lambda p: 255 - p)
            out.paste(native, (32 * i, 0))
    stream = BytesIO()
    out.save(stream, "PNG")
    return stream.getvalue()


def line(id_, text, tags):
    words = []
    start = 0
    for slot, word in enumerate(text.split(" ")):
        if word:
            label = tags[len(words)]
            keys = tuple(sha256(tile(c)).hexdigest() for c in word)
            words.append(
                NS(
                    position=len(words),
                    word=slot,
                    start=start,
                    end=start + len(word),
                    keys=keys,
                    lemma_id=label[0],
                    transliteration=label[1:],
                    upos="TAG",
                    grammatical_gloss="uncertain?",
                )
            )
        start += len(word) + 1
    return NS(id=id_, component="component-" + id_, png=image(text), words=tuple(words))


def test_ink_addresses():
    places = model.decode(image(" Q  QQ Q "))
    assert [row[:3] for row in places] == [(1, 1, 2), (3, 4, 6), (4, 7, 8)]
    assert places[1][3] == places[0][3] * 2
    assert model.decode(image("")) == model.decode(image(" ")) == []


def test_context_contrasts_and_identical_focal():
    training = [
        line("1", "XX Q XX", ["XX", "Lone", "XX"]),
        line("2", "YY Q YY", ["YY", "Rtwo", "YY"]),
    ]
    reader = model.fit(
        training,
        {
            "L": {
                "status": "lexical",
                "edition": "u",
                "wording": ["a", "b"],
                "entries": {"u": [{"row": 5}]},
            },
            "R": {"status": "unknown", "edition": None, "wording": []},
        },
    )
    x = reader.predict(image("XX Q XX"))["words"][1]
    y = reader.predict(image("YY Q YY"))["words"][1]
    assert x["predicted"]["lemma_id"] == "L" and y["predicted"]["lemma_id"] == "R"
    assert (
        x["dictionary"]["wording"] == ["a", "b"]
        and y["dictionary"]["status"] == "unknown"
    )
    for mode in ("majority", "focal"):
        one = reader.predict(image("  Q XX"), mode)["words"][0]
        two = reader.predict(image("YY Q"), mode)["words"][1]
        assert one["marginals"] == two["marginals"]
        assert one["candidates"] == two["candidates"]
        assert one["predicted"]["lemma_id"] == "L"
    unknown = reader.predict(image("Z"))["words"][0]
    assert unknown["status"] == "unknown_form" and not unknown["candidates"]
    assert (
        all(v is None for v in unknown["predicted"].values())
        and unknown["dictionary"] is None
    )


def test_joint_map_differs_from_marginal_and_first_address():
    tags = ["Lone"] * 2 + ["Ltwo"] * 2 + ["Rthree"] * 3
    reader = model.fit([line(str(i), " Q", [tag]) for i, tag in enumerate(tags)], {})
    hit = reader.predict(image("Q"), mode="majority")["words"][0]
    assert hit["joint_map"] == ["R", "three", "TAG", "uncertain?"]
    assert hit["marginals"]["lemma_id"] == [["L", 4 / 7], ["R", 3 / 7]]
    assert hit["candidates"][0]["address"] == dict(
        id="4", component="component-4", position=0, word=1, start=1, end=2
    )
    assert math.fsum(a["p"] for a in hit["candidates"]) == pytest.approx(1.0)


def test_numeric_focal_and_context_formula():
    # Each focal Q occurs once per label. L and R are exclusive to Q, so both
    # receive the same contribution from its focal key. The neighboring XX vs
    # YY changes only offset -1; all its three physical features have p=1/4.
    reader = model.fit(
        [line("x", "X Q", ["Xa", "Lo"]), line("y", "Y Q", ["Ya", "Ro"])], {}
    )
    hit = reader.predict(image("X Q"))["words"][1]
    assert dict(hit["marginals"]["lemma_id"])["L"] == pytest.approx(5 / 9)


def test_restored_process_and_strict_addresses(tmp_path):
    first = line("1", "Q Q", ["Lone", "Rtwo"])
    reader = model.fit([first], {})
    path = reader.save(tmp_path)
    (tmp_path / "fit.json").write_text(
        json.dumps({"files": {path.name: model.file_sha(path)}})
    )
    src, out = tmp_path / "strip.png", tmp_path / "answer.json"
    src.write_bytes(first.png)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.read_tla_words",
            "--source",
            str(src),
            "--model",
            str(tmp_path),
            "--output",
            str(out),
        ],
        check=True,
    )
    assert json.loads(out.read_bytes()) == reader.predict(first.png)
    assert [w["predicted"]["lemma_id"] for w in reader.predict(first.png)["words"]] == [
        "L",
        "R",
    ]
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="digest"):
        model.Reader.load(tmp_path)
    first.words[1].start = 0
    with pytest.raises(ValueError, match="address"):
        model.fit([first], {})


def test_split_order_guard():
    from scripts.train_tla_contextual_reader import checked_lines

    cases = [line("1", "Q", ["La"]), line("2", "R", ["Rb"])]
    roster = [dict(id=c.id, component=c.component) for c in cases]
    probes = []
    assert list(checked_lines(cases, roster, probes)) == cases
    assert probes == [(c.id, c.png) for c in cases]
    with pytest.raises(ValueError, match="membership"):
        list(checked_lines(cases, reversed(roster), []))
    with pytest.raises(ValueError):
        list(checked_lines(cases, roster[:1], []))
