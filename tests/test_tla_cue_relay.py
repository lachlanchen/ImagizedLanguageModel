import json
from types import SimpleNamespace

import pytest

from scripts import write_tla_cue_relay as relay
from scripts import write_tla_glossary as writer
from tests.test_tla_glossary_writer import strip


def test_projection_preserves_complete_visible_words_and_removes_only_image():
    words = [
        dict(position=0, dictionary=None),
        dict(position=1, dictionary={"wording": ["Sitz", "Platz"]}),
    ]
    reader = SimpleNamespace(predict=lambda png, mode: {"words": words})
    cues, raw, request = relay.read_source(reader, strip())
    assert cues == [[2, ["Sitz", "Platz"]]]
    obj = json.loads(raw)
    images = obj["messages"][1].pop("images")
    assert len(images) == 1 and request == writer.compact(obj)
    assert request != raw and b'"images"' not in request
    assert (
        json.loads(request)["messages"][1]["content"]
        == writer.PREFIX + '[[2,["Sitz","Platz"]]]'
    )
    assert "abgebildeten" in obj["messages"][0]["content"]


def test_malformed_source_not_silently_relayed():
    raw = writer.payload(strip(), [])
    obj = json.loads(raw)
    obj["messages"][1]["images"] = []
    with pytest.raises(ValueError):
        relay.remove_attachment(writer.compact(obj))


def test_unknown_cost_stays_unobserved():
    rows = [
        {"relay": {"count": 2, "duration": None}},
        {"relay": {"count": 1, "duration": 0}},
    ]
    assert relay.totals(rows, "relay") == {
        "count": {"sum": 3, "observed": 2},
        "duration": {"sum": 0, "observed": 1},
    }
