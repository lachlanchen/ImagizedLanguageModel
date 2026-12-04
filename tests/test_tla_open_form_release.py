"""Release regressions for known-form invariance and the unseen-word control."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.freeze_tla_open_form_reading import MODES, validate_record


def example(oov):
    address = dict(position=0, word=0, start=0, end=2, form_sha256="ab")
    word = SimpleNamespace(**address, oov=oov)
    old = dict(
        **address,
        status="unknown_form" if oov else "ok",
        predicted={"lemma_id": None if oov else "123"},
        candidates=[],
    )
    arms = {arm: deepcopy(old) for arm in MODES}
    if oov:
        for arm in set(MODES) - {"original"}:
            arms[arm]["predicted"]["lemma_id"] = "456"
    return word, old, arms


def test_known_form_whole_record_is_frozen():
    word, old, arms = example(False)
    validate_record(word, old, arms)
    arms["bag"]["candidates"] = ["different"]
    with pytest.raises(ValueError, match="established"):
        validate_record(word, old, arms)


def test_unseen_word_separate_original_and_query_address():
    word, old, arms = example(True)
    validate_record(word, old, arms)
    arms["original"]["predicted"]["lemma_id"] = "456"
    with pytest.raises(ValueError, match="Original reader"):
        validate_record(word, old, arms)
    arms["original"] = old
    arms["backoff"]["start"] = 1
    with pytest.raises(ValueError, match="misaligned"):
        validate_record(word, old, arms)


def test_open_arm_abstention_is_visible():
    word, old, arms = example(True)
    arms["nearest"] = deepcopy(old)
    with pytest.raises(ValueError, match="no lemma"):
        validate_record(word, old, arms)
