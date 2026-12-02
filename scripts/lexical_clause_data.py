"""Training-only sentence supervision and physical printer alphabet for the lexical writer."""

from functools import lru_cache
import json
import os
from pathlib import Path
import random
import re
import numpy as np
from scripts.etym.word_graph import ROOT, PROMPTS
from scripts.etym.dictionary_stream import tile
from scripts.lexical_request_data import CONTRAST, DIRECT, card_rows, sample_records
from ilm.visual_lm.lexical_clause import STOP, SUBJECT, VALUE, FIRST_LITERAL

override = os.environ.get("ILM_CLAUSE_DIR")
base = Path(override).expanduser().resolve() if override else None
RUN = base / "private" if base else ROOT / "artifacts/lexical_clause_v1"
EVIDENCE = base / "results" if base else ROOT / "references/evidence/lexical_clause_v1"
MODELS = base / "models" if base else ROOT / "models/lexical_clause"
SEED = 261209
# H and V mark copy operations; lowercase prose and historical ink remain distinct.
CLAUSES = {
    "ancestor": "The recorded earlier form of {H} is {V}.",
    "language": "The source lists {V} as the language of origin for {H}.",
    "root": "The root recorded for {H} is {V}.",
    "root_gloss": "In {H}, the root means {V}.",
    "prefix": "The beginning of {H} contains the prefix {V}.",
    "suffix": "The ending of {H} contains the suffix {V}.",
    "base": "The base used in {H} is {V}.",
    "free": "The independent component of {H} is {V}.",
    "sense": "The entry gives {V} as the meaning of {H}.",
    "next": "A later form linked to {H} is {V}.",
    "zh": "The Chinese equivalent given for {H} is {V}.",
    "fr": "The French equivalent given for {H} is {V}.",
    "ja": "The Japanese equivalent given for {H} is {V}.",
    "sound": "字典把「{H}」的讀音記為{V}。",
    "oracle": "「{H}」在甲骨卜辭中的寫法是{V}。",
    "bronze": "青銅器銘文中的「{H}」寫作{V}。",
    "seal": "「{H}」的小篆字形寫作{V}。",
    "liushutong": "《六書通》收錄的「{H}」寫作{V}。",
}


@lru_cache(None)
def supervision():
    cells, ids, actions = [], {}, {}
    for rel, clause in CLAUSES.items():
        seq = []
        for part in re.split(r"(\{[HV]\})", clause):
            if part in ("{H}", "{V}"):
                seq.append(SUBJECT if part == "{H}" else VALUE)
            else:
                for ch in part:
                    glyph = tile(ch)
                    key = glyph.tobytes()
                    if key not in ids:
                        ids[key] = len(cells) + FIRST_LITERAL
                        cells.append(glyph)
                    seq.append(ids[key])
        actions[rel] = seq + [STOP]
    return np.stack(cells), actions


def span_patterns():
    rules = []
    for frames in (CONTRAST, DIRECT):
        for lang in frames.values():
            for t in lang:
                t = t.replace("{}", "{a}")
                exp = (
                    re.escape(t)
                    .replace(re.escape("{a}"), "(?P<requested>.+?)")
                    .replace(re.escape("{b}"), ".+?")
                )
                rules.append(re.compile(exp))
    return rules


def training():
    cards = card_rows("train")
    records = sample_records(cards)
    rules = span_patterns()
    data = []
    for r in records:
        t = r["paired"]
        bounds = (-1, -1)
        for rule in rules:
            match = rule.fullmatch(t)
            if match:
                bounds = match.span("requested")
                break
        data.append((t, r["target"], r["keys"], bounds, r["source"], r["head"]))
    pool = json.loads(
        (ROOT / "references/evidence/word_graph_requests_v1/requests.json").read_text()
    )["requests"]
    rng = random.Random(SEED)
    by_rel = {
        k: [(s, h, list(v)) for (s, h), v in cards.items() if k in v] for k in PROMPTS
    }
    for item in pool:
        if item["part"] != "pool":
            continue
        rel = item["relation"]
        for _ in range(8):
            s, h, keys = (
                rng.choice(by_rel[rel]) if by_rel[rel] else ("pool", "", list(PROMPTS))
            )
            data.append((item["text"], rel, keys, (-1, -1), s, h))
    return data
