"""Build paired training replies, optical question banks and attested origin predicates."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
import numpy as np
from safetensors.torch import load_file
import torch
from scripts.etym.dictionary_parts import ROOT
from scripts.etym.dictionary_stream import tile
from scripts.prepare_pictured_origin_prose import mentions
from scripts.train_pictured_origin_prose import QUESTIONS, records, reading

MISSING = "Not recorded."
# These expressions specify what a predicate asserts. Only prefixes found on actual training
# entries for their relation are available to construct supervision.
PREDICATES = {
    "borrowed": {"borrowed from", "borrowing from", "a borrowing from"},
    "inherited": {"inherited from"},
    "derived": {"derived from"},
    "calque": {"calque of", "a calque of"},
    "partial calque": {"partial calque of", "a partial calque of"},
    "transliteration": {"transliteration of", "a transliteration of"},
    "phono-semantic matching": {"phono-semantic matching of"},
}
NEUTRAL = {"from", "from the"}
for word in (
    "learned borrowing",
    "unadapted borrowing",
    "semi-learned borrowing",
    "orthographic borrowing",
):
    PREDICATES[word] = {word + " from", "a " + word + " from", "an " + word + " from"}

NARROW = [list(group) for group in QUESTIONS] + [
    [
        "Give the gloss.",
        "What does the earlier word mean?",
        "Read its meaning.",
        "Show the original term's sense.",
    ]
]
# Training-only compositional wordings. Neither question bank consults the new evaluation panel.
NOUNS = [
    (
        [
            "origin of this word",
            "etymology",
            "origin story",
            "historical derivation",
            "word's ancestry",
            "derivation of the entry",
            "word history",
        ],
        [
            "詞源",
            "這個字的來歷",
            "這個詞的來源",
            "詞源說明",
            "這個詞的演變",
            "詞條的語源",
            "歷史淵源",
        ],
    ),
    (
        [
            "earlier written word",
            "ancestor word",
            "original spelling",
            "form in the donor language",
            "source term",
            "word it came from",
            "older expression",
            "original word",
        ],
        [
            "原來的拼法",
            "原詞",
            "來源詞的原文",
            "祖形",
            "原來那個詞",
            "早期的詞形",
            "源詞",
            "原始詞形",
        ],
    ),
    (
        [
            "source language",
            "original tongue",
            "donor language",
            "language of the source",
            "name of the language",
            "language that supplied it",
        ],
        [
            "來源語言",
            "原詞所屬的語言",
            "語言名稱",
            "源語",
            "哪一種語言",
            "原本使用的語言",
        ],
    ),
    (
        [
            "meaning of the earlier term",
            "recorded definition",
            "dictionary gloss",
            "earlier word's sense",
            "original meaning",
            "meaning recorded for the source",
            "definition of the original word",
        ],
        [
            "原詞的意思",
            "詞義",
            "原始含義",
            "原詞的釋義",
            "詞條記載的解釋",
            "原詞所表示的意思",
            "詞義註解",
        ],
    ),
]
FRAMES = [
    [
        "I'd like the {}.",
        "Could you tell me the {} for this entry?",
        "Give the {}.",
        "What is the {}?",
        "Please report its {}.",
        "I am looking for the {}.",
        "Read the {} from this page.",
        "Which line tells me the {}?",
        "What does the entry say about its {}?",
        "Can you identify its {} for me?",
    ],
    [
        "這裡的{}是什麼？",
        "請告訴我{}。",
        "我想知道{}。",
        "這個條目怎麼寫{}？",
        "請說明{}。",
        "書中記載的{}是什麼？",
        "能不能幫我查一下{}？",
        "請從條目中找出{}。",
    ],
]
TAILS = [
    (
        [
            "Include the source form, its language and any meaning supplied.",
            "Mention the ancestor, its language and any recorded definition.",
            "Tell how it arose and what the older term meant, if that is recorded.",
        ],
        [
            "請交代原詞、語言以及有記錄的詞義。",
            "包括來源語言、早期形式和書中記載的含義。",
            "有註明意思的話也請寫下來。",
        ],
    ),
    (
        [
            "Just give the spelling, without commentary.",
            "I want the word itself.",
            "Please omit the language name.",
        ],
        ["只寫這個詞本身。", "不用加上語言名稱。", "請只給原文拼法。"],
    ),
    (
        [
            "Only the language name, please.",
            "Leave out the ancestral spelling.",
            "No explanation is needed.",
        ],
        ["只回答語言名稱。", "不要列出原詞拼法。", "只需說出是哪種語言。"],
    ),
    (
        [
            "If none is listed, say so.",
            "Just the meaning, or say if there is none.",
            "Omit the spelling and language.",
        ],
        [
            "未註明時請說未記錄。",
            "只回答含義，如果沒有就告訴我。",
            "不需要原詞的拼法和語言。",
        ],
    ),
]


def questions(expanded):
    out = [list(x) for x in NARROW]
    if not expanded:
        return out
    pool = json.loads(
        (ROOT / "references/evidence/word_graph_requests_v1/requests.json").read_text()
    )["requests"]
    for j, k in ((1, "ancestor"), (2, "language")):
        out[j].extend(
            r["text"] for r in pool if r["part"] == "pool" and r["relation"] == k
        )
    for i in range(4):
        for lang in range(2):
            for term in NOUNS[i][lang]:
                for frame in FRAMES[lang]:
                    stem = frame.format(term)
                    out[i].append(stem)
                    out[i].extend(
                        stem + (" " if lang == 0 else "") + tail
                        for tail in TAILS[i][lang]
                    )
        out[i] = sorted(set(out[i]))
    return out


def prefix(row):
    a, l, rel, _ = row["values"]
    text = row["text"]
    i = text.index(l)
    if text[i + len(l) :].startswith(" " + a) and text[
        :i
    ].strip().lower() in NEUTRAL | PREDICATES.get(rel, set()):
        return text[:i]
    return None


def prepare():
    rows = records("train")
    original = ROOT / "models/pictured_origin_prose/repeated.safetensors"
    atlas = load_file(str(original))["atlas"]
    codes = {glyph.numpy().tobytes(): i + 1 for i, glyph in enumerate(atlas)}
    cap = len(atlas) + 1

    @lru_cache(None)
    def literals(text):
        return [codes[tile(ch).tobytes()] for ch in text]

    options = defaultdict(Counter)
    for r in rows:
        opening = prefix(r)
        if opening:
            options[r["values"][2]][opening] += 1
    fallback = max(
        (
            item
            for group in options.values()
            for item in group
            if item.strip().lower() in NEUTRAL
        ),
        key=lambda s: sum(c[s] for c in options.values()),
    )
    summary = Counter()

    def supported(r, gloss):
        rel = r["values"][2]
        opening = prefix(r)
        if opening:
            summary["retained_prefix"] += 1
        else:
            summary["transferred_prefix"] += 1
            candidates = options[rel]
            opening = candidates.most_common(1)[0][0] if candidates else fallback
        return (
            literals(opening)
            + [cap + 1]
            + literals(" ")
            + [cap]
            + (
                literals(" (“") + [cap + 3] + literals("”).")
                if gloss
                else literals(".")
            )
        )

    def sourced(r, gloss):
        text = r["text"]
        spans = [
            (*mentions(text, v)[0].span(), j) for j, v in enumerate(r["values"][:2])
        ]
        if gloss:
            for m in mentions(text, gloss):
                if all(m.end() <= start or m.start() >= end for start, end, _ in spans):
                    spans.append((*m.span(), 3))
        start = 0
        seq = []
        for left, right, j in sorted(spans):
            seq.extend(literals(text[start:left]))
            seq.append(cap + j)
            start = right
        return seq + literals(text[start:])

    texts = sorted({v for r in rows for v in r["values"]})
    index = {v: i for i, v in enumerate(texts)}
    paths = defaultdict(list)
    for r in rows:
        for mask in (False, True):
            g = "" if mask else r["values"][3]
            paths["original", mask].append(sourced(r, g) + [0])
            paths["supported", mask].append(supported(r, g) + [0])

    def matrix(seq):
        a = np.full((len(seq), max(map(len, seq))), -100, np.int16)
        for i, s in enumerate(seq):
            a[i, : len(s)] = s
        return torch.from_numpy(a).cuda()

    return dict(
        atlas=atlas,
        cap=cap,
        paths={k: matrix(v) for k, v in paths.items()},
        pages=torch.tensor(
            [[index[v] for v in r["values"]] for r in rows], device="cuda"
        ),
        features=torch.from_numpy(np.stack([reading(t) for t in texts])).cuda(),
        empty=index[""],
        missing=literals(MISSING) + [0],
        summary=dict(summary),
        prefixes=dict(options),
    )
