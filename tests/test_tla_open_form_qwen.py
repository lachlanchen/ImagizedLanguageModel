import base64
import json

from scripts import freeze_tla_open_form_qwen as subject


def test_blind_candidate_order_and_two_images():
    ranked = [str(i) for i in range(8)]
    dictionaries = {k: {"status": "german", "wording": ["Wort"]} for k in ranked[:-1]}
    choices = subject.choices("dev", "w", ranked, dictionaries)
    assert choices == subject.choices("dev", "w", ranked[::-1], dictionaries)
    assert (
        len(choices) == 8
        and next(r for r in choices if r["lemma_id"] == "7")["dictionary_available"]
        is False
    )
    user = json.loads(subject.payload(b"line", b"word", 3, choices))["messages"][1]
    assert list(map(base64.b64decode, user["images"])) == [b"line", b"word"]
    assert "word 4 " in user["content"]
    assert json.loads(user["content"].split("\n", 1)[1]) == choices
    assert all(
        set(r) == {"letter", "lemma_id", "record", "dictionary_available"}
        for r in choices
    )


def test_natural_single_letter_only():
    choices = [{"letter": "A", "lemma_id": "303"}]
    assert subject.answer({"text": " A\n", "stop": "eos"}, choices) == ("A", "303")
    for text, stop in [
        ("A", "cap"),
        ("A", "failed"),
        ("A.", "eos"),
        ("a", "eos"),
        ("The answer is A", "eos"),
        ("", "eos"),
    ]:
        assert subject.answer({"text": text, "stop": stop}, choices) == (None, None)
