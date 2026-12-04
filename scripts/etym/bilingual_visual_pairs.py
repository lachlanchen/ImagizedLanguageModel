"""Read native bilingual TRAIN pairs. Machine-translated PAWS-X requires its own stratum."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json

from scripts.etym import bilingual_sentence_supervision as corpus

PREPARATION_SHA256 = "88878ae0c420a2660c1c1233eddfc35f6fcbd8f5745079225048042bd7d6e5ba"


@dataclass(slots=True, frozen=True)
class VisualPair:
    id: str
    source: str
    component: str
    zh: tuple[str, ...]
    en: tuple[str, ...]
    weight: float
    provenance: corpus.Pair


def train(stratum="tatoeba_kaikki"):
    """Yield opaque tile sequences and provenance. Weight sums to one per Chinese image in the requested stratum."""
    groups = {
        "tatoeba_kaikki": {"tatoeba", "kaikki"},
        "tatoeba": {"tatoeba"},
        "kaikki": {"kaikki"},
        "paws_machine": {"paws"},
    }
    if stratum not in groups:
        raise ValueError(f"Expected one of {tuple(groups)}")
    path = corpus.OUT / "preparation.json"
    corpus.require(
        corpus.data.native.hashfile(path) == PREPARATION_SHA256,
        "Unrecognized bilingual TRAIN release",
    )
    files = json.loads(path.read_bytes())["files"]
    for name in ("train.jsonl.gz", "characters.json"):
        corpus.require(
            corpus.data.native.hashfile(corpus.OUT / name) == files[name],
            "Changed " + name,
        )
    chars = json.loads((corpus.OUT / "characters.json").read_bytes())
    counts = Counter(
        r["zh_ink"]
        for r in corpus.data.native.read_rows(corpus.OUT / "train.jsonl.gz")
        if r["domain"] in groups[stratum]
    )
    keybytes = {c: bytes.fromhex(k) for c, k in chars.items()}
    for p, r in corpus.train():
        if p.domain not in groups[stratum]:
            continue

        def physical(text, expected):
            if sha256(b"".join(keybytes[c] for c in text)).hexdigest() != expected:
                raise ValueError("TRAIN row image disagrees with release: " + p.id)
            return tuple(chars[c] for c in text)

        yield VisualPair(
            p.id,
            p.domain,
            r["component"],
            physical(p.zh, r["zh_ink"]),
            physical(p.en, r["en_ink"]),
            1 / counts[r["zh_ink"]],
            p,
        )
