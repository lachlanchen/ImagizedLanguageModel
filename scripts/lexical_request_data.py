"""Training wordings and real co-occurring book, graph and historical entry fields."""

from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
from scripts.etym.word_graph import ROOT, PROMPTS, WORK

PUBLIC = ROOT / "references/evidence/lexical_request_transfer_v1"
run_root = os.environ.get("ILM_LEXICAL_REQUEST_RUN_DIR")
RUN = Path(run_root).expanduser().resolve() if run_root else None
RESULT = RUN / "results" if RUN else PUBLIC
WEIGHTS = RUN / "weights" if RUN else ROOT / "models/lexical_request"
PRIVATE = RUN / "private" if RUN else ROOT / "artifacts/lexical_request_transfer_v1"
NAMES = sorted(PROMPTS)
PAIRS = [
    ("ancestor", "language"),
    ("root", "root_gloss"),
    ("oracle", "bronze"),
    ("bronze", "seal"),
    ("sense", "sound"),
]
SEED = 261205

EN = {
    "ancestor": [
        "ancestral form",
        "earlier word",
        "original spelling",
        "word it came from",
        "donor word",
        "source word",
        "historical ancestor",
        "etymon",
    ],
    "language": [
        "source language",
        "donor language",
        "language of origin",
        "language it came from",
        "original tongue",
        "language of the ancestor",
        "name of the language",
    ],
    "root": [
        "root",
        "underlying root",
        "root form",
        "spelling of the root",
        "root letters",
        "lexical root",
        "root itself",
    ],
    "root_gloss": [
        "root meaning",
        "meaning of the root",
        "root definition",
        "sense of the root",
        "gloss of its root",
        "idea the root expresses",
        "what its root means",
    ],
    "prefix": [
        "prefix",
        "part at the beginning",
        "initial affix",
        "letters attached at the front",
    ],
    "suffix": ["suffix", "word ending", "last affix", "letters attached at the end"],
    "base": ["base", "base word", "underlying word", "word before the suffix"],
    "free": ["free morpheme", "independent component", "part used on its own"],
    "sense": [
        "meaning",
        "definition",
        "sense of this word",
        "gloss of the entry",
        "what the word means",
    ],
    "next": ["later form", "newer spelling", "descendant of the word"],
    "zh": ["Chinese equivalent", "Chinese translation", "word in Mandarin"],
    "ja": ["Japanese translation", "Japanese equivalent", "word in Japanese"],
    "fr": ["French translation", "French equivalent", "word in French"],
}
ZH = {
    "oracle": [
        "甲骨文",
        "甲骨字形",
        "刻在龜甲上的形體",
        "甲骨卜辭中的字",
        "商代刻辭字形",
        "龜甲獸骨上的寫法",
    ],
    "bronze": [
        "金文",
        "青銅器銘文字形",
        "鐘鼎文",
        "鑄在銅器上的字",
        "古代銅器上的寫法",
        "青銅銘文",
    ],
    "seal": ["小篆", "篆文字形", "秦篆", "篆書", "篆體寫法", "秦代的小篆字形"],
    "liushutong": ["六書通", "六書通收錄的字形", "六書通的寫法"],
    "sense": [
        "字義",
        "這個字的意義",
        "含義",
        "意思",
        "釋義",
        "這個字表示什麼",
        "字的本義",
    ],
    "sound": [
        "讀音",
        "發音",
        "這個字怎麼念",
        "現代漢語拼音",
        "普通話的讀法",
        "念法",
        "這個字的音",
    ],
}

DIRECT = {
    "en": [
        "Give me the {}.",
        "What is the {}?",
        "Write down the {}.",
        "Show the {} for this entry.",
        "I need the {}.",
        "Please identify the {}.",
        "Which is its {}?",
        "Tell me the {}.",
    ],
    "zh": [
        "請給我{}。",
        "我要查{}。",
        "請指出{}。",
        "告訴我{}。",
        "我想知道{}。",
        "把{}寫出來。",
        "請問{}是什麼？",
        "這一條的{}呢？",
    ],
}
CONTRAST = {
    "en": [
        "I want the {a}, not the {b}.",
        "Give the {a} instead of the {b}.",
        "Skip the {b} and show the {a}.",
        "Rather than the {b}, tell me the {a}.",
        "Which is the {a}? Leave out the {b}.",
        "I already know the {b}. What is the {a}?",
        "Please distinguish the two. I need the {a}, not the {b}.",
        "Ignore the {b}; supply the {a}.",
    ],
    "zh": [
        "我要的是{a}，不要{b}。",
        "請給我{a}而非{b}。",
        "別寫{b}，請寫{a}。",
        "不用說{b}，告訴我{a}。",
        "我已經知道{b}，想查{a}。",
        "只要{a}，請略去{b}。",
        "與其告訴我{b}，不如給我{a}。",
        "請先撇開{b}，說說{a}。",
    ],
}


def card_rows(split):
    groups = defaultdict(lambda: defaultdict(set))
    for row in json.loads((WORK / "corpus.json").read_text())["triples"]:
        if row["split"] == split:
            groups[row["src"], row["head"]][row["rel"]].add(row["target"])
    return {
        key: {k: next(iter(v)) for k, v in fields.items() if len(v) == 1}
        for key, fields in groups.items()
    }


def train_pairs(cards):
    groups = defaultdict(list)
    for (src, w), card in cards.items():
        for a, b in combinations(sorted(card), 2):
            if card[a] != card[b] and ((a in ZH and b in ZH) or (a in EN and b in EN)):
                groups[a, b].append((src, w, sorted(card)))
    return groups


def direct_wordings(rel):
    texts = list(PROMPTS[rel][:3])
    for lang, lex in [("en", EN), ("zh", ZH)]:
        texts.extend(t.format(s) for t in DIRECT[lang] for s in lex.get(rel, []))
    return list(dict.fromkeys(texts))


def sample_records(cards):
    import random

    rand = random.Random(SEED)
    groups = train_pairs(cards)
    pairs = sorted(groups)
    records = []
    for _ in range(8192):
        a, b = rand.choice(pairs)
        src, w, keys = rand.choice(groups[a, b])
        lang = "zh" if a in ZH and b in ZH else "en"
        lex = ZH if lang == "zh" else EN
        x, y = rand.choice(lex[a]), rand.choice(lex[b])
        contrast = rand.choice(CONTRAST[lang])
        frame = rand.choice(DIRECT[lang])
        keep_direct = rand.random() < 0.35
        for target, first, second in [(a, x, y), (b, y, x)]:
            direct = frame.format(first)
            if rand.random() < 0.15:
                direct = rand.choice(PROMPTS[target][:3])
            records.append(
                dict(
                    target=target,
                    head=w,
                    source=src,
                    keys=keys,
                    direct=direct,
                    paired=direct
                    if keep_direct
                    else contrast.format(a=first, b=second),
                )
            )
    return records
