"""Prepare a training-only supplement and read its attested phrases from native PNGs."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.etym import prepare_kaikki_chinese_senses as src
from scripts.etym.prepare_duan_commentary import hashfile, line, read_rows

ROOT = src.ROOT
OLD = src.PUBLIC / "train.senses.jsonl.gz"
CHARS = src.PUBLIC / "characters.json"
EXTRA = ROOT / "datasets/ilm_etym/zh/usage_lexicon_extra.jsonl.gz"
EVIDENCE = ROOT / "references/evidence/visual_usage_lexicon"
PREP = EVIDENCE / "preparation.json"
PROTOCOL = ROOT / "references/visual_usage_lexicon_protocol.md"


def old_rows():
    for record in read_rows(OLD):
        for gloss, loc in zip(record["candidates"], record["locators"], strict=True):
            yield dict(head=record["head"], gloss=gloss, loc=loc)


def pins(dump):
    receipt = json.loads(src.RECEIPT.read_bytes())
    actual = {path.name: hashfile(path) for path in (OLD, CHARS)}
    for path in (OLD, CHARS):
        if actual[path.name] != receipt["files"][path.name]:
            raise ValueError(f"Changed original bank {path.name}")
    if hashfile(dump) != src.COMPRESSED_SHA256:
        raise ValueError("Unexpected source edition")
    return dict(
        source_sha256=src.COMPRESSED_SHA256,
        original_files=actual,
        original_receipt_sha256=hashfile(src.RECEIPT),
        protocol_sha256=hashfile(PROTOCOL),
    )


def supplement(dump, dest):
    bound = pins(dump)
    chars = json.loads(CHARS.read_bytes())
    reps = src.signatures(chars)
    family, _, _, raw_sha, size = src.source_index(dump, Counter())
    receipt = json.loads(src.RECEIPT.read_bytes())
    if (raw_sha, size) != (
        receipt["uncompressed_sha256"],
        receipt["uncompressed_bytes"],
    ):
        raise ValueError("Family index does not reproduce the source edition")

    def pair(h, g):
        return src.signature(h, reps), src.signature(g, reps)

    old = {pair(r["head"], r["gloss"]) for r in old_rows()}
    if len(old) != receipt["counts"]["train"]["distinct_candidate_glosses"]:
        raise ValueError("Old physical pair census differs")
    previous_heads = {h for h, _ in old}
    old_seen = set()
    seen = set()
    heads = set()
    families = set()
    rejected = Counter()
    with gzip.open(dump, "rb") as f, gzip.GzipFile(
        filename="", fileobj=dest, mode="wb", mtime=0
    ) as out:
        for raw_index, blob in enumerate(f, 1):
            r = json.loads(blob)
            h = src.entry_head(r)
            if not h:
                continue
            root = family.root(h)
            if src.split(root) != "train":
                continue
            for n, sense in enumerate(r.get("senses", [])):
                g = src.definition(sense)
                if not g:
                    continue
                key = pair(h, g)
                if None in key:
                    rejected["unrenderable"] += 1
                    continue
                if key in old:
                    old_seen.add(key)
                    continue
                if key in seen:
                    rejected["duplicate_extra"] += 1
                    continue
                seen.add(key)
                heads.add(key[0])
                families.add(root)
                out.write(line(dict(head=h, gloss=g, family=root, loc=[raw_index, n])))
    if old_seen != old:
        raise ValueError(
            f"Could not replay {len(old-old_seen)} previous training pairs"
        )
    return dict(
        **bound,
        additional_pairs=len(seen),
        previous_pairs=len(old),
        total_pairs=len(old) + len(seen),
        previous_heads=len(previous_heads),
        heads_with_extra=len(heads),
        new_heads=len(heads - previous_heads),
        total_heads=len(previous_heads | heads),
        families_with_extra=len(families),
        skipped=dict(rejected),
        attribution=receipt["attribution"],
    )


def prepare(dump):
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    if PREP.exists():
        bound = json.loads(PREP.read_bytes())
        if hashfile(EXTRA) != bound["extra_sha256"] or any(
            bound.get(k) != v for k, v in pins(dump).items()
        ):
            raise ValueError("Completed release does not match")
        return
    # The receipt marks a completed release; a partial build never overwrites an accepted one.
    with NamedTemporaryFile(dir=EXTRA.parent) as staged:
        metadata = supplement(dump, staged)
        staged.flush()
        metadata["extra_sha256"] = hashfile(Path(staged.name))
        if EXTRA.exists():
            if hashfile(EXTRA) != metadata["extra_sha256"]:
                raise ValueError("Conflicting existing supplement")
        else:
            import os

            os.link(staged.name, EXTRA)
    PREP.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


class Lexicon:
    """Read exact glyph spans; Unicode strings are source-attribution sidecars."""

    def __init__(self, extra=True):
        keys = json.loads(CHARS.read_bytes())
        bank = defaultdict(list)
        self.keys = keys
        for source, records in (
            ("previous", old_rows()),
            ("additional", read_rows(EXTRA) if extra else ()),
        ):
            for r in records:
                bank[src.encode(r["head"], keys)].append((source, r))
        self.bank = dict(bank)
        self.lengths = sorted({len(seq) for seq in bank})

    def matches(self, head, usage):
        """Yield physical phrase spans with all definitions in original source order."""
        occurrence = [
            (i, i + len(head))
            for i in range(len(usage) - len(head) + 1)
            if usage[i : i + len(head)] == head
        ]
        for i in range(len(usage)):
            for width in self.lengths:
                end = i + width
                if end > len(usage):
                    break
                entry = self.bank.get(usage[i:end])
                if entry is None:
                    continue
                overlap = any(
                    i < b and a < end and (i < a or b < end) for a, b in occurrence
                )
                contains = any(
                    i <= a and b <= end and (i < a or b < end) for a, b in occurrence
                )
                yield i, end, overlap, contains, entry

    def lookup(self, head_image, usage_image):
        head, usage = src.read_strip(head_image), src.read_strip(usage_image)
        return [
            dict(
                span=[i, end],
                overlaps_and_extends=ov,
                contains_and_extends=contains,
                entries=[
                    dict(**r, bank=bank, ink=src.encode(r["gloss"], self.keys))
                    for bank, r in rs
                ],
            )
            for i, end, ov, contains, rs in self.matches(head, usage)
        ]


def main():
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--dump", type=Path, default=src.DUMP)
    q = sub.add_parser("lookup")
    q.add_argument("--head", type=Path, required=True)
    q.add_argument("--usage", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.dump)
        print(PREP)
    else:
        with Image.open(a.head) as h, Image.open(a.usage) as u:
            print(json.dumps(Lexicon().lookup(h, u), ensure_ascii=False))


if __name__ == "__main__":
    main()
