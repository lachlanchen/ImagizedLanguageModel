"""Account for every failed question pair using the already frozen output images."""

from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from scripts.adapt_dictionary_questions import ARCHIVE
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import RESULTS
from scripts.train_dictionary_parts import write_json


def main():
    dest = RESULTS / "error_counts.json"
    if dest.exists():
        raise FileExistsError("The archived-output recount already exists")
    expected = json.loads((RESULTS / "variation.json").read_text())
    assert expected["archive"] == sha(ARCHIVE)
    scores = defaultdict(Counter)
    balance = defaultdict(Counter)
    repeated = {}
    with ZipFile(ARCHIVE) as z:
        for r in json.loads(z.read("records.json")):
            if not r["probe"].startswith("new_"):
                continue
            g, arm = r["lang"], r["arm"]
            x, y = r["output"]
            a, b = r["target"]
            assert a != b
            good = (x, y) == (a, b)
            s = scores[arm + "_" + g]
            s["pairs"] += 1
            s["both_correct"] += good
            s["identical_replies"] += x == y
            s["identical_at_one_correct_answer"] += x == y and x in (a, b)
            s["reversed"] += (x, y) == (b, a)
            key = (g, r["head"], r["source_id"], r["probe"])
            if arm == "repeated":
                assert key not in repeated
                repeated[key] = good
            else:
                old = repeated.pop(key)
                balance[g]["gained"] += good and not old
                balance[g]["lost"] += old and not good
    assert not repeated
    for g, v in balance.items():
        a, b = (scores[x + "_" + g]["both_correct"] for x in ("repeated", "varied"))
        assert a + v["gained"] == b + v["lost"]
    write_json(
        dest, dict(scores=dict(scores), balance=dict(balance), archive=sha(ARCHIVE))
    )


if __name__ == "__main__":
    main()
