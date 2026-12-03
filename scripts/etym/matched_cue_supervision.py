"""Matched native cue supervision, in sealed TRAIN pair order, left side first.

load().rows contains two observations per pair. A model receives exactly the same
head and example in both conditions. The true word is the original gloss's tile
slice at gloss_span; the exchanged word is the mate's true word. The registered
same-head pairs can reuse source rows. No row or pair is sampled in this loader.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from scripts.etym import kaikki_cue_words as cues
from scripts.etym import prepare_kaikki_chinese_senses as data

OUT = data.ROOT / "references/evidence/matched_cue_supervision"
RECEIPT = OUT / "binding.json"
QUALITY_SHA = "4558794523c18cf2e89df8a3d592b2f7485224df215f5c980154a0ad5fce0002"


@dataclass(frozen=True, slots=True)
class Row:
    pair_index: int
    side: int
    row_id: str
    mate_id: str
    head: cues.Sequence
    example: cues.Sequence
    gloss: cues.Sequence
    true_word: cues.Sequence
    exchanged_word: cues.Sequence
    weight: int
    row_degree: int
    family: str
    loc: tuple[int, int, int]
    witness: str
    gloss_span: tuple[int, int]
    translation_spans: cues.Spans


@dataclass(frozen=True, slots=True)
class Bank:
    rows: tuple[Row, ...]
    palette: dict[str, bytes]


def earliest(side):
    start, end, w = min((a, b, w.word) for w in side.cues for a, b in w.gloss)
    witness = next(c for c in side.cues if c.word == w)
    return (start, end), witness


def load():
    """Use only the qualified TRAIN release. weight is always 1, including reused links."""
    if data.native.hashfile(cues.PUBLIC / "quality.json") != QUALITY_SHA:
        raise ValueError("Changed cue qualification")
    native = cues.load()
    degrees = Counter(s.row_id for pair in native.pairs for s in pair)
    family = {
        r["id"]: r["family"]
        for r in data.native.read_rows(cues.PUBLIC / "addresses.jsonl.gz")
    }
    rows = []
    for i, pair in enumerate(native.pairs):
        selected = [earliest(s) for s in pair]
        links = [native.links[s.row_id] for s in pair]
        words = [
            link.gloss[a:b] for link, ((a, b), _) in zip(links, selected, strict=True)
        ]
        if (
            links[0].head != links[1].head
            or links[0].example == links[1].example
            or links[0].gloss == links[1].gloss
            or not all(words)
            or words[0] == words[1]
            or family[pair[0].row_id] != family[pair[1].row_id]
        ):
            raise ValueError(f"Invalid opposition at TRAIN pair {i}")
        for j, side in enumerate(pair):
            link = links[j]
            span, witness = selected[j]
            rows.append(
                Row(
                    pair_index=i,
                    side=j,
                    row_id=side.row_id,
                    mate_id=pair[1 - j].row_id,
                    head=link.head,
                    example=link.example,
                    gloss=link.gloss,
                    true_word=words[j],
                    exchanged_word=words[1 - j],
                    weight=1,
                    row_degree=degrees[side.row_id],
                    family=family[side.row_id],
                    loc=link.loc,
                    witness=witness.word,
                    gloss_span=span,
                    translation_spans=witness.translation,
                )
            )
    return Bank(tuple(rows), native.palette)


def ordered_digest(rows):
    """SHA-256 of compact JSON lines of ordered observations including both labels."""
    h = sha256()
    for r in rows:
        h.update(
            data.native.line(
                [
                    r.pair_index,
                    r.side,
                    r.row_id,
                    r.mate_id,
                    r.weight,
                    r.head,
                    r.example,
                    r.true_word,
                    r.exchanged_word,
                ]
            )
        )
    return h.hexdigest()


def receipt():
    bank = load()
    rows = bank.rows
    inputs = sha256()
    marginal = Counter()
    exchanged = Counter()
    heads = set()
    families = set()
    distinct = Counter()
    word_types = set()
    surface_ids = {}

    def word_id(word):
        if word not in surface_ids:
            surface_ids[word] = sha256(b"".join(map(bytes.fromhex, word))).hexdigest()
        return surface_ids[word]

    ledger = []
    for r in rows:
        a = word_id(r.true_word)
        b = word_id(r.exchanged_word)
        marginal[(r.family, r.head, a)] += r.weight
        exchanged[(r.family, r.head, b)] += r.weight
        distinct[r.row_id] += 1
        heads.add(r.head)
        families.add(r.family)
        word_types.add(r.witness)
        inputs.update(
            data.native.line(
                [r.pair_index, r.side, r.row_id, r.mate_id, r.weight, r.head, r.example]
            )
        )
        ledger.append(
            dict(
                pair_index=r.pair_index,
                side=r.side,
                row_id=r.row_id,
                mate_id=r.mate_id,
                family=r.family,
                loc=r.loc,
                weight=r.weight,
                row_degree=r.row_degree,
                word=r.witness,
                gloss_span=r.gloss_span,
                translation_spans=r.translation_spans,
                true_word_sha256=a,
                exchanged_word_sha256=b,
            )
        )
    if marginal != exchanged or any(r.row_degree != distinct[r.row_id] for r in rows):
        raise ValueError("Training arm marginals/weights differ")
    counts = Counter()
    for (_, _, word), n in marginal.items():
        counts[word] += n
    OUT.mkdir(parents=True, exist_ok=True)
    data.native.write_gzip(OUT / "rows.jsonl.gz", (data.native.line(r) for r in ledger))
    result = dict(
        pair_source_sha256=data.native.hashfile(cues.PUBLIC / "pairs.jsonl.gz"),
        address_source_sha256=data.native.hashfile(cues.PUBLIC / "addresses.jsonl.gz"),
        cue_bank_sha256=cues.CENSUS_SHA,
        quality_sha256=QUALITY_SHA,
        cue_loader_sha256=data.native.hashfile(Path(cues.__file__)),
        adapter_sha256=data.native.hashfile(Path(__file__)),
        ordered_sha256=ordered_digest(rows),
        inputs_sha256=inputs.hexdigest(),
        marginal_sha256=sha256(data.native.line(sorted(counts.items()))).hexdigest(),
        row_addresses_sha256=data.native.hashfile(OUT / "rows.jsonl.gz"),
        pairs=len(rows) // 2,
        rows=len(rows),
        distinct_links=len(distinct),
        pictured_heads=len(heads),
        variant_families=len(families),
        selected_native_word_surfaces=len(counts),
        selected_lexical_words=len(word_types),
        max_row_degree=max(distinct.values()),
        side_weight=1,
        equal_weighted_native_marginal_per_head=True,
        row_order="Original TRAIN pairs in file order; left side then right. Indices are zero-based.",
        provenance="Original CC BY-SA 4.0 Wiktionary example and gloss PNGs and raw addresses are in the qualified TRAIN cue release.",
    )
    RECEIPT.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2))
