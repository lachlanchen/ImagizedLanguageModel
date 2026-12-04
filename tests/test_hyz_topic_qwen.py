"""The supplemental parser accepts only a normally stopped literal topic code."""

from scripts.run_hyz_topic_qwen import parse_choice
from scripts.reserve_hyz_topic_qwen import CODES, prepare, wire, PUBLIC
from zipfile import ZipFile


def test_closed_answer_codes():
    for code in CODES:
        assert parse_choice(" " + code + "\n", "eos") == (code, "valid")
    assert parse_choice("unavailable", "eos") == (None, "abstain")
    assert parse_choice("Weather.", "eos") == (None, "invalid")
    assert parse_choice("weather", "cap") == (None, "cap")
    assert parse_choice("", "failed") == (None, "failed")


def test_same_pictured_inputs_as_sealed_requests():
    plan, bodies = prepare()
    assert wire.compact(plan) == (PUBLIC / "reservation.json").read_bytes()
    assert len({r["piece"] for r in plan["cases"]}) == 45
    with ZipFile(PUBLIC / "requests.zip") as bank:
        assert bodies == [bank.read(f"{i:03d}.request.json") for i in range(1, 46)]
