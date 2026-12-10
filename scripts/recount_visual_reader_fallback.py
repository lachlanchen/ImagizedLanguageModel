"""Verify both pictured QA panels against the original SQuAD development file."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
FALLBACK = EVIDENCE / "visual_reader_fallback"


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def words(text):
    letters = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(?:the|a|an)\b", " ", letters).split()


def verify_answer(text, references, stored):
    prediction = words(text)
    gold = [words(ref) for ref in references]
    assert stored["exact"] == (prediction in gold)
    f1 = []
    for answer in gold:
        overlap = (Counter(prediction) & Counter(answer)).total()
        f1.append(2 * overlap / (len(prediction) + len(answer)) if overlap else 0.0)
    assert abs(stored["f1"] - max(f1)) < 1e-12


def main():
    source = ROOT / "data/raw/squad_v1.1/dev-v1.1.json"
    source_hash = sha(source.read_bytes())
    assert source_hash == "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
    originals = {}
    for article in read(source)["data"]:
        for paragraph in article["paragraphs"]:
            page = " ".join(paragraph["context"].split())
            for qa in paragraph["qas"]:
                originals[qa["id"]] = (page, article["title"], qa)
    first_panel = read(EVIDENCE / "visual_page_reuse/questions.json")
    for row in first_panel:
        page, _, qa = originals[row["id"]]
        assert row["answer"] == page[slice(*row["bounds"])]
        verify_answer(row["answer"], [a["text"] for a in qa["answers"]], row)
    rows = read(FALLBACK / "answers.json")
    reservation = read(FALLBACK / "reservation.json")
    result = read(FALLBACK / "result.json")
    assert sha((FALLBACK / "answers.json").read_bytes()) == result["outputs"]
    assert sha((FALLBACK / "reservation.json").read_bytes()) == result["reservation"]
    assert len(set(r["page"] for r in rows)) == len(rows) == 96
    assert not {r["page"] for r in first_panel}.intersection(r["page"] for r in rows)
    assert reservation["threshold"] == np.percentile(reservation["confidence"], 75)
    articles = {}
    for i, (row, reserved) in enumerate(zip(rows, reservation["sources"], strict=True)):
        page, title, qa = originals[row["id"]]
        gold = [a["text"] for a in qa["answers"]]
        assert row["answers"] == gold and row["title"] == title
        assert row["question"] == " ".join(qa["question"].split())
        assert row["id"] == reserved["id"] and row["page"] == reserved["page"] == sha(page.encode())
        native = row["native"]
        assert native["text"] == page[slice(*native["bounds"])]
        selected = "native" if native["confidence"] >= reservation["threshold"] else "qwen"
        assert row["hybrid"]["route"] == selected
        for key in ("text", "stop", "bounds"):
            assert row["hybrid"][key] == row[selected][key]
        for arm in ("native", "qwen", "hybrid"):
            verify_answer(row[arm]["text"], gold, row[arm])
        articles.setdefault(title, []).append(i)
    # One record per article containing question count, score differences and elapsed time.
    groups = []
    for members in articles.values():
        block = [rows[i] for i in members]
        groups.append([len(block), *(sum(r["hybrid"][k] - r["qwen"][k] for r in block)
                                    for k in ("exact", "f1")),
                       *(sum(np.mean(r[arm]["times"]) for r in block) for arm in ("qwen", "hybrid"))])
    indices = np.random.Generator(np.random.PCG64(20261221)).integers(len(groups), size=(10000, len(groups)))
    n, exact, f1, qwen, hybrid = np.array(groups)[indices].sum(axis=1).T
    for name, values in (("exact", exact/n), ("f1", f1/n), ("speedup", qwen/hybrid)):
        np.testing.assert_allclose(np.percentile(values, (2.5, 97.5)), result["comparisons"][name]["ci"], atol=1e-12)
    counts = {arm: sum(r[arm]["exact"] for r in rows) for arm in ("native", "qwen", "hybrid")}
    assert all(result["arms"][arm]["exact"] == count for arm, count in counts.items())
    receipt = dict(source_sha256=source_hash, answers_sha256=result["outputs"], reference_checked=len(first_panel)+len(rows),
                   fallback_questions=len(rows), articles=len(groups), exact=counts, paired_intervals_checked=3)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
