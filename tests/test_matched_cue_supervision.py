"""Independent reconstruction of both label assignments from TRAIN locators."""

from collections import Counter
import json

from scripts.etym import matched_cue_supervision as matched
from scripts.etym import prepare_kaikki_chinese_senses as data


def test_full_matched_supervision_replays_from_original_train_strips():
    bank = matched.load()
    receipt = json.loads(matched.RECEIPT.read_bytes())
    assert matched.ordered_digest(bank.rows) == receipt["ordered_sha256"]
    original = matched.cues.PUBLIC
    locations = {
        r["id"]: r for r in data.native.read_rows(original / "addresses.jsonl.gz")
    }
    subset = {r["id"]: r for r in data.train() if r["id"] in locations}
    pairs = list(data.native.read_rows(original / "pairs.jsonl.gz"))
    degree = Counter(i for p in pairs for i in p["rows"])
    true = Counter()
    exchanged = Counter()
    for i, p in enumerate(pairs):
        left, right = bank.rows[2 * i : 2 * i + 2]
        assert left.head == right.head and left.example != right.example
        for j, (own, mate) in enumerate(((left, right), (right, left))):
            row_id = p["rows"][j]
            loc = locations[row_id]
            raw = subset[row_id]
            assert (
                own.pair_index,
                own.side,
                own.row_id,
                own.mate_id,
                own.row_degree,
            ) == (i, j, row_id, p["rows"][1 - j], degree[row_id])
            assert (own.head, own.example, own.gloss, own.loc, own.family) == (
                raw["head"],
                raw["example"],
                raw["gloss"],
                tuple(loc["loc"]),
                loc["family"],
            )
            position, word = min(
                (span, w)
                for w in p["witnesses"][j]
                for span in loc["spans"][w]["gloss"]
            )
            start, end = position
            assert own.gloss_span == (start, end) and own.witness == word
            assert (
                own.true_word == raw["gloss"][start:end]
                and own.exchanged_word == mate.true_word
            )
            assert own.true_word != own.exchanged_word and own.weight == 1
            assert own.translation_spans == tuple(
                map(tuple, loc["spans"][word]["translation"])
            )
            true[own.family, own.head, own.true_word] += own.weight
            exchanged[own.family, own.head, own.exchanged_word] += own.weight
    assert len(bank.rows) == 2 * len(pairs) == 4180 and true == exchanged
