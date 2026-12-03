"""Locate bidirectional training cues in authentic English word-image runs."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/kaikki_translation_cues"
REG = ROOT / "references/kaikki_translation_cues_protocol.md"
PREP_SHA = "a11b077d573da40ebf6fd09eabcf87b5a4466a64c59fe074902b0233bd5d06b0"
REG_SHA = "d354d1c8bac2dc0b5d0be4bf9a45ae907a98015759217d4076d27ff926fd4603"


def digest(s):
    return sha256(s.encode()).hexdigest()


def key_head(keys):
    return digest("cue-head-v1|" + "".join(keys))


def key_pair(first, second):
    return digest("cue-pair-v1|" + "|".join(sorted((first, second))))


def stops():
    return set(REG.read_text().split("```text\n")[1].split("```")[0].split())


def spans(tiles, alphabet, excluded):
    """None denotes an ambiguous alphabetic cell. It invalidates the entire run."""
    words = defaultdict(list)
    start = None
    letters = []
    for i, k in enumerate((*tiles, "")):
        if k in alphabet:
            if start is None:
                start = i
            letters.append(alphabet[k])
        elif start is not None:
            if len(letters) >= 3 and None not in letters:
                w = "".join(letters)
                if w not in excluded:
                    words[w].append((start, i))
            start = None
            letters = []
    return dict(words)


def load_training():
    if (
        data.native.hashfile(data.RECEIPT) != PREP_SHA
        or data.native.hashfile(REG) != REG_SHA
    ):
        raise ValueError("Source registration mismatch")
    raw = list(data.native.read_rows(data.PUBLIC / "train.jsonl.gz"))
    rows = list(data.train())
    meanings = defaultdict(set)
    for x, r in zip(raw, rows, strict=True):
        assert x["id"] == r["id"]
        for k in ("gloss", "translation"):
            for ch, tile in zip(x[k] or "", r[k] or (), strict=True):
                meanings[tile].add(ch)
    alphabet = {}
    for tile, chars in meanings.items():
        if any(ch.isalpha() for ch in chars):
            normal = {ch.lower() for ch in chars if ch.isascii() and ch.isalpha()}
            alphabet[tile] = (
                next(iter(normal))
                if len(normal) == 1
                and all(ch.isascii() and ch.isalpha() for ch in chars)
                else None
            )
    stop = stops()

    @lru_cache(maxsize=None)
    def tokenize(keys):
        return spans(keys, alphabet, stop)

    by_head = defaultdict(list)
    for i, r in enumerate(rows):
        g = tokenize(r["gloss"])
        t = tokenize(r["translation"] or ())
        r.update(g=g, t=t, intersection=g.keys() & t.keys(), union=g.keys() | t.keys())
        if r["translation"]:
            by_head[r["head"]].append(i)
    return raw, rows, by_head, alphabet


class Pictures:
    def __init__(self, z, palette):
        self.archive = z
        self.palette = palette
        self.hashes = {}

    def get(self, keys):
        if keys not in self.hashes:
            buf = BytesIO()
            data.strip(keys, self.palette).save(buf, format="PNG")
            payload = buf.getvalue()
            with Image.open(BytesIO(payload)) as im:
                assert data.read_strip(im) == keys
            h = sha256(payload).hexdigest()
            self.archive.writestr(ZipInfo(h + ".png"), payload)
            self.hashes[keys] = h
        return self.hashes[keys]


def sides(rows, ids):
    """Enumerate each distinct gloss-image pair on the same pictured head."""
    groups = defaultdict(list)
    for i in ids:
        groups[rows[i]["gloss"]].append(i)
    for left, right in combinations(groups.values(), 2):
        for i in left:
            a = rows[i]
            for j in right:
                b = rows[j]
                if a["example"] != b["example"]:
                    yield (
                        i,
                        j,
                        sorted(a["intersection"] - b["union"]),
                        sorted(b["intersection"] - a["union"]),
                    )


def write_json(path, r):
    path.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")


def panel(out, selected, rows, raw, bank):
    directory = out / "blind"
    directory.mkdir()
    cards = []
    key = []
    with ZipFile(directory / "images.zip", "w") as z:
        pic = Pictures(z, bank)

        def view(i, k):
            return dict(text=raw[i][k], png=pic.get(rows[i][k]))

        for head, (_, i, j, wa, wb) in selected:
            h = key_head(head)
            card_id = digest("cue-review-v1|" + h)
            pair = (i, j)
            # Separate salted orderings; neither reads the placement of the opposite list.
            examples = sorted(
                pair,
                key=lambda q: digest(
                    "cue-review-example-v1|" + "".join(rows[q]["example"])
                ),
            )
            candidates = sorted(
                pair,
                key=lambda q: digest(
                    "cue-review-gloss-v1|" + "".join(rows[q]["gloss"])
                ),
            )
            cards.append(
                dict(
                    id=card_id,
                    head=view(i, "head"),
                    examples=[
                        dict(
                            example=view(q, "example"),
                            translation=view(q, "translation"),
                        )
                        for q in examples
                    ],
                    candidates=[view(q, "gloss") for q in candidates],
                )
            )
            key.append(
                dict(
                    id=card_id,
                    head_rank=h,
                    row_ids=[rows[q]["id"] for q in examples],
                    targets=[candidates.index(q) for q in examples],
                    witnesses=[wa if q == i else wb for q in examples],
                )
            )
    cards.sort(key=lambda c: c["id"])
    packet = dict(
        instructions="Read the pictured headword, usages, attached translations and both independently ordered candidate definitions. Select a single definition per usage only when its sense is clear. Give one exact English content word shared by the chosen definition and translation, and a case-specific reason whether it identifies the Chinese headword sense. Mark ambiguous, incidental and uncertain cues accordingly. Candidate indices are zero-based.",
        images_sha256=data.native.hashfile(directory / "images.zip"),
        attribution="English Wiktionary contributors via Kaikki, CC BY-SA 4.0. Normalized and rasterized usage material. Entry histories resolve from pictured headwords.",
        cases=cards,
    )
    write_json(directory / "packet.json", packet)
    data.native.write_gzip(
        out / "sample_key.jsonl.gz", (data.native.line(r) for r in key)
    )


def build(out):
    raw, rows, by_head, alphabet = load_training()
    n = Counter()
    counts = Counter()
    multiplicity = Counter()
    used_words = set()
    used_ids = set()
    best = {}
    eligible_senses = set()
    eligible_pairs = set()
    pair_file = out / "pairs.jsonl.gz"

    def scan():
        for head, ids in by_head.items():
            for i, j, a, b in sides(rows, ids):
                n["distinct_gloss_and_example_row_pairs"] += 1
                counts[bool(a) + bool(b)] += 1
                if not (a and b):
                    continue
                x, y = rows[i], rows[j]
                used_ids.update((i, j))
                for idx, words in ((i, a), (j, b)):
                    used_words.update(words)
                    multiplicity[len(words)] += 1
                    eligible_senses.add((head, rows[idx]["gloss"]))
                eligible_pairs.add((head, frozenset((x["gloss"], y["gloss"]))))
                k = key_pair(x["id"], y["id"])
                if head not in best or k < best[head][0]:
                    best[head] = (k, i, j, a, b)
                yield data.native.line(dict(rows=[x["id"], y["id"]], witnesses=[a, b]))

    data.native.write_gzip(pair_file, scan())
    selected = sorted(best.items(), key=lambda item: key_head(item[0]))[:24]
    bank = data.palette()
    with ZipFile(out / "images.zip", "w") as z:
        pictures = Pictures(z, bank)

        def addresses():
            for i in sorted(used_ids):
                r = rows[i]
                yield data.native.line(
                    dict(
                        id=r["id"],
                        head=raw[i]["head"],
                        family=raw[i]["family"],
                        loc=raw[i]["loc"],
                        page=data.source_page(raw[i]["head"]),
                        png={
                            k: pictures.get(r[k])
                            for k in ("head", "example", "gloss", "translation")
                        },
                        spans={
                            w: dict(gloss=r["g"][w], translation=r["t"][w])
                            for w in sorted(r["intersection"])
                        },
                    )
                )

        data.native.write_gzip(out / "addresses.jsonl.gz", addresses())
    panel(out, selected, rows, raw, bank)
    links_with_overlap = {i for i, r in enumerate(rows) if r["intersection"]}
    metrics = dict(
        registered_sha256=REG_SHA,
        preparation_sha256=PREP_SHA,
        source_code_sha256=data.native.hashfile(Path(__file__)),
        training_raw_sha256=data.native.hashfile(data.PUBLIC / "train.jsonl.gz"),
        train_links=len(rows),
        with_translation=sum(len(v) for v in by_head.values()),
        translated_heads=len(by_head),
        links_with_own_word=len(links_with_overlap),
        heads_with_own_word=len({rows[i]["head"] for i in links_with_overlap}),
        eligible_links=len(used_ids),
        eligible_glosses_by_head=len(eligible_senses),
        eligible_gloss_pairs_by_head=len(eligible_pairs),
        eligible_pictured_heads=len(best),
        eligible_preparation_families=len({raw[i]["family"] for i in used_ids}),
        train_english_letter_tiles=len(alphabet),
        excluded_or_ambiguous_letter_tiles=sum(x is None for x in alphabet.values()),
        distinct_gloss_and_example_row_pairs=n["distinct_gloss_and_example_row_pairs"],
        row_pairs_by_sides_with_exclusive_cue={i: counts[i] for i in range(3)},
        witness_count_per_qualified_pair_side=dict(sorted(multiplicity.items())),
        distinct_qualifying_cue_words=len(used_words),
        sample_heads=len(selected),
        readback_verified_unique_pngs=len(pictures.hashes),
        files={
            str(p.relative_to(out)): data.native.hashfile(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
        attribution="English Wiktionary contributors, October 2026 dump via Kaikki/Wiktextract. Selection and rasterized derivatives under CC BY-SA 4.0. Per-entry attribution in addresses.jsonl.gz.",
    )
    write_json(out / "census.json", metrics)
    return metrics


if __name__ == "__main__":
    if PUBLIC.exists():
        raise SystemExit("Existing release")
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        out = Path(tmp) / "release"
        out.mkdir()
        stats = build(out)
        out.rename(PUBLIC)
    print(json.dumps({k: v for k, v in stats.items() if k != "files"}))
