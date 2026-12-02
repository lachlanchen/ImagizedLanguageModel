"""Prepare a headword-disjoint stream of dictionary prose and pictured questions."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np

from scripts.etym.dictionary_parts import CORPUS, ROOT, cell, coverage, read_json
from scripts.etym.prepare_reference_shelf import PRIVATE

WORK = ROOT / "artifacts/dictionary_stream_v1"
WEIGHTS = ROOT / "models/dictionary_stream"
RESULTS = ROOT / "references/evidence/dictionary_stream_v1"
QUESTION_FILE = RESULTS / "questions.json"
ARCHIVES = ROOT / "publication/ilm-nature/evidence"
if run_dir := os.environ.get("ILM_DICTIONARY_RUN_DIR"):
    run = Path(run_dir).resolve()
    WORK, WEIGHTS, RESULTS, ARCHIVES = (
        run / subdir for subdir in ("private", "weights", "results", "archives")
    )
SEED = 261203
QUESTIONS = {
    "en": (
        (
            "What was the source word?",
            "Which ancestral form is given?",
            "What earlier word is cited?",
        ),
        (
            "What did the source word mean?",
            "Give its recorded meaning.",
            "What is its gloss?",
        ),
    ),
    "zh": (
        ("此字本義為何？", "請給出字義。", "此字作何解？"),
        ("哪個字作聲符？", "此字從何聲？", "請指出聲旁。"),
    ),
}


def tile(ch):
    im = cell(ch, 0)
    out = np.zeros((32, 32), np.uint8)
    left = (32 - im.shape[1]) // 2
    out[:, left : left + im.shape[1]] = im
    return out


def held(head):
    key = unicodedata.normalize("NFKC", head).casefold().strip()
    return (
        int.from_bytes(sha256(("etym-stream|" + key).encode()).digest()[:8], "big") % 10
        == 0
    )


def records():
    targets = {}
    for row in read_json(CORPUS / "en/words.jsonl.gz"):
        a = row.get("ancestry", [])
        if a and a[0].get("term") and a[0].get("gloss"):
            targets[(row["word"], row["etymology_number"])] = (
                a[0]["term"],
                a[0]["gloss"],
            )
    for row in read_json(CORPUS / "en/etymology_text_00.jsonl.gz"):
        key = row["word"], row["etymology_number"]
        if key not in targets:
            continue
        term, gloss = targets[key]
        prose = row["text"].split("\n")[0]
        # Match the term and its own gloss together; an entry may describe several ancestors.
        pair = re.search(
            r"(?<!\w)" + re.escape(term) + r"\s*\(“" + re.escape(gloss) + r"”\)", prose
        )
        if pair:
            yield (
                "en",
                key[0],
                str(key[1]),
                prose,
                (term, gloss),
                (pair.start(), prose.index("“", pair.start()) + 1),
            )
    for row in read_json(CORPUS / "zh/shuowen.jsonl.gz"):
        prose = row["text"]
        sense = re.match(r"([^。，；：也]{1,40})也。", prose)
        parts = row.get("phonetic", [])
        if sense and len(parts) == 1 and len(parts[0]) == 1:
            sound = re.search(re.escape(parts[0]) + r"[亦省]?聲", prose)
            if sound:
                yield (
                    "zh",
                    row["char"],
                    str(row["id"]),
                    prose,
                    (sense[1], parts[0]),
                    (0, sound.start()),
                )


def private_prose():
    for key in ("ayto", "jin-root", "jin-affix", "oracle-epub"):
        with sqlite3.connect(
            f"file:{PRIVATE / (key+'.sqlite3')}?mode=ro", uri=True
        ) as db:
            if key == "oracle-epub":
                for head, seg in db.execute(
                    "SELECT head,segments FROM entry_block ORDER BY rowid"
                ):
                    if head:
                        yield (
                            key,
                            re.split(r"[（(]", head)[0],
                            "".join(s.get("text", "") for s in json.loads(seg)),
                        )
            else:
                for head, body in db.execute(
                    "SELECT head,body FROM entry_plain ORDER BY id"
                ):
                    yield key, head, body


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    allowed = coverage(0, False)
    qa = []
    for lang, head, rid, body, answers, pos in records():
        prefix = head + (" — " if lang == "en" else "：")
        page = (prefix + body)[:160]
        pos = [p + len(prefix) for p in pos]
        if (
            answers[0] == answers[1]
            or any(
                not 0 < len(a) <= 40 or page[p : p + len(a)] != a
                for p, a in zip(pos, answers)
            )
            or not all(ord(c) in allowed for c in page)
        ):
            continue
        qa.append(
            dict(
                lang=lang,
                head=head,
                id=rid,
                page=page,
                pos=pos,
                answers=answers,
                held=held(head),
            )
        )
    prose = [(r["lang"], r["head"], r["page"]) for r in qa]
    prose.extend(private_prose())
    windows = [[], []]
    seen = set()
    for source, head, body in prose:
        if not head.strip():
            continue
        body = " ".join(body.split())
        for start in range(0, min(512, len(body)), 64):
            w = body[start : start + 65]
            if len(w) < 11 or not all(ord(c) in allowed for c in w):
                continue
            windows[int(held(head))].append((source, w))
    # Exclude any identical held window from training, including repeated book formulas.
    held_text = {w for _, w in windows[1]}
    rng = np.random.default_rng(SEED)
    selected = []
    for part, rows in enumerate(windows):
        unique = []
        for idx in rng.permutation(len(rows)):
            source, w = rows[idx]
            if w not in seen and (part or w not in held_text):
                unique.append((source, w))
                seen.add(w)
        selected.append(unique[: 60000 if not part else 6000])
    path = WORK / "corpus.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(qa=qa, lm=selected), ensure_ascii=False))
    temp.replace(path)
    print("QA", Counter((r["lang"], r["held"]) for r in qa))
    print("LM", [Counter(s for s, w in part) for part in selected])


if __name__ == "__main__":
    prepare()
