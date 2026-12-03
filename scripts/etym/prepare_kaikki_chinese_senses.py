"""Build or read native Chinese usage examples from the pinned Kaikki edition."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory
import time
from unicodedata import normalize
from urllib.parse import quote

import regex
from PIL import Image, ImageOps

from scripts.etym import prepare_duan_commentary as native

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/kaikki_chinese_senses"
REG = ROOT / "references/kaikki_chinese_senses_protocol.md"
DUMP = ROOT / "artifacts/kaikki_chinese_senses/kaikki.org-dictionary-Chinese.jsonl.gz"
URL = "https://kaikki.org/dictionary/Chinese/kaikki.org-dictionary-Chinese.jsonl.gz"
RECEIPT = PUBLIC / "preparation.json"
HAN = regex.compile(r"\p{sc=Han}")
HEAD = regex.compile(r"\p{sc=Han}{1,16}")
EXAMPLE = regex.compile(r"[\p{sc=Han}\p{P}\p{Nd} ]{2,128}")
LATIN = regex.compile(r"\p{sc=Latin}")
CREDITS = {
    "ref",
    "reference",
    "references",
    "source",
    "sources",
    "author",
    "work",
    "isbn",
    "title",
    "attribution",
    "url",
    "quotation",
}
ORTHO = {"Traditional-Chinese", "Simplified-Chinese"}
SPACE = bytes(1024)
COMPRESSED_SHA256 = "9663c01322014cea417fbe4812cc073ca2d6a6998946edb244bf4f26853819c9"


def digest_bytes(b):
    return sha256(b).hexdigest()


def clean(s):
    return " ".join(normalize("NFC", s).split()) if isinstance(s, str) else ""


def rank(namespace, *fields):
    return sha256(native.line([namespace, *fields])).hexdigest()


def split(key):
    bucket = (
        int.from_bytes(
            sha256(("kaikki-zh-family-v1|" + key).encode()).digest()[:8], "big"
        )
        % 10
    )
    return "train" if bucket < 8 else ("dev" if bucket == 8 else "test")


def simple(values):
    words = sorted(set(values))
    if not words:
        return {}
    result = subprocess.run(
        ["uconv", "-x", "Traditional-Simplified"],
        input=("\n".join(words) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    return dict(
        zip(words, result.stdout.decode().rstrip("\n").split("\n"), strict=True)
    )


class Families:
    def __init__(self):
        self.parents = {}

    def root(self, head):
        parent = self.parents.setdefault(head, head)
        while parent != self.parents[parent]:
            parent = self.parents[parent]
        while head != parent:
            previous = head
            head = self.parents[head]
            self.parents[previous] = parent
        return parent

    def connect(self, left, right):
        a, b = sorted([self.root(left), self.root(right)])
        self.parents[b] = a


def aliases(row):
    for f in row.get("forms", []):
        if ORTHO.intersection(f.get("tags", [])):
            yield clean(f.get("form"))
    for s in row.get("senses", []):
        tags = set(s.get("tags", []))
        gloss = " ".join(s.get("glosses", [])).lower()
        if ORTHO & tags or regex.search(
            r"\b(traditional|simplified)( chinese)? (form|spelling) of\b", gloss
        ):
            for f in s.get("alt_of", []) + s.get("form_of", []):
                yield clean(f.get("word"))


def charset_bank(chars):
    chars = set(chars) - {" "}
    codes, bank, _, losses = native.make_palette(
        [{"pairs": [("".join(sorted(chars)), "")]}]
    )
    keys = {ch: digest_bytes(bank[i]) for ch, i in codes.items()}
    keys[" "] = digest_bytes(SPACE)
    return keys, {digest_bytes(tile): tile for tile in [*bank, SPACE]}, losses


def signatures(keys):
    """Reduce texts to a unique character spelling for each distinct ink sequence."""
    representatives = {}
    return {ch: representatives.setdefault(keys[ch], ch) for ch in sorted(keys)}


def signature(text, reps):
    try:
        return "".join(map(reps.__getitem__, text))
    except KeyError:
        return None


def english(s, limit):
    return 2 <= len(s) <= limit and LATIN.search(s) and not HAN.search(s)


def credit(s):
    return any(s.get(k) for k in CREDITS)


def definition(sense):
    gloss = next((g for s in reversed(sense.get("glosses", [])) if (g := clean(s))), "")
    tags = sense.get("tags", [])
    if (
        credit(sense)
        or sense.get("form_of")
        or sense.get("alt_of")
        or {
            "form-of",
            "alt-of",
            "translation-hub",
            "no-gloss",
            "empty-gloss",
        }.intersection(tags)
        or regex.match(
            r"(?i)^(?:alternative|simplified|traditional|obsolete|variant) (?:chinese )?(?:form|spelling) of\b",
            gloss,
        )
    ):
        return ""
    return gloss if english(gloss, 180) else ""


def entry_head(row):
    head = clean(row.get("word"))
    return head if row.get("lang_code") == "zh" and HEAD.fullmatch(head) else None


@dataclass(frozen=True, slots=True)
class Link:
    head: str
    example: str
    gloss: str
    translation: str | None
    loc: tuple
    family: str


def collect(path, families, stats):
    defs = defaultdict(dict)
    links = []
    chars = set()
    with gzip.open(path, "rb") as f:
        for line_no, b in enumerate(f, 1):
            row = json.loads(b)
            head = entry_head(row)
            if not head:
                continue
            family = families.root(head)
            is_train = split(family) == "train"
            for si, sense in enumerate(row.get("senses", [])):
                g = definition(sense)
                if not g:
                    stats["sense_rejected"] += 1
                    continue
                defs[head].setdefault(g, (line_no, si))
                chars.update(g)
                stats["eligible_definition_records_before_render"] += 1
                for ei, ex in enumerate(sense.get("examples", [])):
                    if ex.get("type") != "example" or credit(ex):
                        stats["example_quotation_credited_or_untyped"] += 1
                        continue
                    example = clean(ex.get("text"))
                    if not EXAMPLE.fullmatch(example) or len(HAN.findall(example)) < 2:
                        stats["example_language_or_length"] += 1
                        continue
                    t = None
                    if is_train:
                        raw_t = clean(ex.get("translation") or ex.get("english"))
                        if english(raw_t, 240):
                            t = raw_t
                            chars.update(t)
                    links.append(Link(head, example, g, t, (line_no, si, ei), family))
                    chars.update(example)
    return defs, links, chars


def source_index(path, stats):
    families = Families()
    digest = sha256()
    size = 0
    with gzip.open(path, "rb") as f:
        for b in f:
            digest.update(b)
            size += len(b)
            row = json.loads(b)
            stats["dump_records"] += 1
            head = entry_head(row)
            if head:
                stats["headed_records"] += 1
                families.root(head)
                for alt in aliases(row):
                    if HEAD.fullmatch(alt):
                        families.connect(head, alt)
    folded = simple(families.parents)
    for h, s in folded.items():
        families.connect(h, s)
    head_chars = set("".join(families.parents))
    keys, _, _ = charset_bank(head_chars)
    reps = signatures(keys)
    seen = {}
    for head in list(families.parents):
        ink = signature(head, reps)
        if ink:
            families.connect(head, seen.setdefault(ink, head))
    return families, head_chars, folded, digest.hexdigest(), size


def resolve(links, reps, folded, stats):
    """Reject split and label collisions before retaining the first identical link."""
    example_forms = simple(x.example for x in links)
    split_tags = {}
    gloss_tags = {}
    bad_split, bad_gloss = set(), set()
    valid = []
    for x in links:
        e = signature(x.example, reps)
        g = signature(x.gloss, reps)
        h = signature(x.head, reps)
        if None in (h, e, g):
            stats["example_unrenderable_field"] += 1
            continue
        s = example_forms[x.example]
        lemma = folded[x.head]
        if lemma not in s or not regex.search(
            r"[\p{sc=Han}\p{Nd}]", s.replace(lemma, "", 1)
        ):
            stats["example_insufficient_head_context"] += 1
            continue
        part = split(x.family)
        for k in (("ink", e), ("simp", s)):
            if split_tags.setdefault(k, part) != part:
                bad_split.add(k)
            fg = (x.family, k)
            if gloss_tags.setdefault(fg, g) != g:
                bad_gloss.add(fg)
        valid.append((x, h, e, g, s))
    keep = []
    seen = set()
    for x, h, e, g, s in valid:
        ks = (("ink", e), ("simp", s))
        if any(k in bad_split for k in ks):
            stats["cross_split_example_removed"] += 1
        elif any((x.family, k) in bad_gloss for k in ks):
            stats["family_conflicting_gloss_removed"] += 1
        elif (h, e, g) in seen:
            stats["same_head_duplicate_ink"] += 1
        else:
            seen.add((h, e, g))
            keep.append((x, h, e, g, s))
    return keep


def source_page(head):
    return "https://en.wiktionary.org/wiki/" + quote(head, safe="")


def panel(rows):
    by_head = defaultdict(lambda: defaultdict(list))
    for row in rows:
        _, h, _, g, _ = row
        by_head[h][g].append(row)
    eligible = sorted(
        (h for h, gs in by_head.items() if len(gs) >= 2),
        key=lambda h: (rank("roster", h), h),
    )
    families = set()
    cases, refs = [], []
    for h in eligible:
        group = by_head[h]
        gs = sorted(group, key=lambda g: (rank("pair", h, g), g))[:2]
        pair = [
            min(group[g], key=lambda r: (rank("member", h, r[2]), r[0].loc)) for g in gs
        ]
        first = pair[0][0]
        if first.family in families:
            continue
        families.add(first.family)
        if len(cases) >= 256:
            continue
        assert pair[0][4] != pair[1][4] and pair[0][2] != pair[1][2]
        case_id = rank("head-id", h)
        order_g = sorted(pair, key=lambda r: rank("visible-gloss", h, r[3]))
        order_e = sorted(pair, key=lambda r: rank("visible-example", h, r[2]))
        gs = [r[3] for r in order_g]
        cases.append(
            dict(
                id=case_id,
                head_text=first.head,
                page=source_page(first.head),
                examples=[
                    dict(id=rank("example-id", h, r[2]), text=r[0].example)
                    for r in order_e
                ],
                candidates=[
                    dict(id=rank("gloss-id", h, r[3]), text=r[0].gloss) for r in order_g
                ],
            )
        )
        refs.append(
            dict(
                id=case_id,
                targets=[gs.index(r[3]) for r in order_e],
                locators=[r[0].loc for r in order_e],
            )
        )
    return cases, refs, len(eligible), len(families)


def encode(text, keys):
    return tuple(map(keys.__getitem__, text))


def strip(keys, palette):
    if not keys:
        raise ValueError("Empty strip")
    canvas = Image.new("L", (32 * len(keys), 32))
    for i, key in enumerate(keys):
        canvas.paste(Image.frombytes("L", (32, 32), palette[key]), (32 * i, 0))
    return ImageOps.invert(canvas)


def read_strip(image):
    if image.mode != "L" or image.height != 32 or image.width == 0 or image.width % 32:
        raise ValueError("Expected an unpadded 32-pixel grayscale strip")
    ink = ImageOps.invert(image)
    return tuple(
        digest_bytes(ink.crop((i, 0, i + 32, 32)).tobytes())
        for i in range(0, image.width, 32)
    )


def checked_png(text, keys, bank):
    seq = encode(text, keys)
    buf = BytesIO()
    strip(seq, bank).save(buf, format="PNG")
    with Image.open(BytesIO(buf.getvalue())) as im:
        if read_strip(im) != seq:
            raise ValueError("PNG readback differs")
    return digest_bytes(buf.getvalue())


def dump_lines(out, name, rows):
    native.write_gzip(out / name, (native.line(r) for r in rows))


def run(path, out):
    start = time.monotonic()
    stats = Counter()
    if native.hashfile(path) != COMPRESSED_SHA256:
        raise ValueError("Unexpected compressed edition digest")
    if native.hashfile(native.FONT) != native.FONT_HASH:
        raise ValueError("Unexpected font bytes")
    families, head_chars, folded, digest, size = source_index(path, stats)
    if size != 1214692243:
        raise ValueError("Unexpected uncompressed edition size")
    print("Indexed head families", flush=True)
    defs, links, chars = collect(path, families, stats)
    keys, bank, losses = charset_bank(chars | head_chars)
    reps = signatures(keys)
    kept = resolve(links, reps, folded, stats)
    print("Resolved examples", len(kept), flush=True)
    by_split = defaultdict(list)
    for r in kept:
        by_split[split(r[0].family)].append(r)
    train_rows = by_split["train"]
    inventories = defaultdict(dict)
    for head, gs in defs.items():
        h = signature(head, reps)
        if not h or split(families.root(head)) != "train":
            continue
        for g, loc in gs.items():
            sig = signature(g, reps)
            if sig is not None:
                inventories[h].setdefault(sig, (g, loc))
    heads = {h: x.head for x, h, _, _, _ in train_rows}
    counts = {}
    for part, rs in by_split.items():
        counts[part] = dict(
            links=len(rs),
            heads=len({r[1] for r in rs}),
            families=len({r[0].family for r in rs}),
        )
    rows = []
    family_audit = defaultdict(set)
    for p, rs in by_split.items():
        family_audit[p] = {x.family for x, *_ in rs}
    for x, h, e, g, _ in train_rows:
        t = (
            x.translation
            if x.translation and signature(x.translation, reps) is not None
            else None
        )
        rows.append(
            dict(
                id=rank("link-id", h, e, g),
                head=x.head,
                example=x.example,
                gloss=x.gloss,
                translation=t,
                loc=x.loc,
                family=x.family,
            )
        )
    counts["train"].update(
        translations=sum(bool(r["translation"]) for r in rows),
        heads_with_negatives=sum(len(inventories[h]) > 1 for h in heads),
        examples_with_negatives=sum(len(inventories[r[1]]) > 1 for r in train_rows),
        distinct_candidate_glosses=sum(len(inventories[h]) for h in heads),
    )
    dump_lines(out, "train.jsonl.gz", rows)
    dump_lines(
        out,
        "train.senses.jsonl.gz",
        (
            dict(
                head=heads[h],
                candidates=[g for g, _ in inventories[h].values()],
                locators=[loc for _, loc in inventories[h].values()],
            )
            for h in sorted(heads)
        ),
    )
    pngs = sha256()
    replay = 0
    for p in ("dev", "test"):
        cases, refs, n, nf = panel(by_split[p])
        counts[p].update(
            eligible_heads=n, eligible_families=nf, selected_heads=len(cases)
        )
        for case in cases:
            values = [
                case["head_text"],
                *(v["text"] for k in ("examples", "candidates") for v in case[k]),
            ]
            for value in values:
                pngs.update(bytes.fromhex(checked_png(value, keys, bank)))
                replay += 1
        dump_lines(out, p + ".sources.jsonl.gz", cases)
        dump_lines(out, p + ".references.jsonl.gz", refs)
    # Store only tile images needed by the released data. A shared font is available
    # during preparation; inference and label joins can use these exact bytes.
    used = set(" ")
    for r in rows:
        for field in ("head", "example", "gloss", "translation"):
            used.update(r[field] or "")
    for h in heads:
        for g, _ in inventories[h].values():
            used.update(g)
    for p in ("dev", "test"):
        for c in native.read_rows(out / (p + ".sources.jsonl.gz")):
            used.update(c["head_text"])
            for v in c["examples"] + c["candidates"]:
                used.update(v["text"])
    selected_keys = {ch: keys[ch] for ch in sorted(used)}
    tile_keys = sorted(set(selected_keys.values()))
    native.write_gzip(out / "tiles.bin.gz", (bank[k] for k in tile_keys))
    (out / "characters.json").write_bytes(native.line(selected_keys))
    for k in tile_keys:
        if read_strip(strip([k], bank)) != (k,):
            raise ValueError("Tile replay failed")
    for i, a in enumerate(("train", "dev", "test")):
        for b in ("train", "dev", "test")[i + 1 :]:
            assert family_audit[a].isdisjoint(family_audit[b])
            for idx in (2, 4):
                assert {r[idx] for r in by_split[a]}.isdisjoint(
                    {r[idx] for r in by_split[b]}
                )
    files = {p.name: native.hashfile(p) for p in sorted(out.iterdir())}
    return dict(
        source_url=URL,
        compressed_sha256=native.hashfile(path),
        compressed_bytes=path.stat().st_size,
        uncompressed_sha256=digest,
        uncompressed_bytes=size,
        protocol_sha256=native.hashfile(REG),
        builder_sha256=native.hashfile(Path(__file__)),
        renderer_sha256=native.hashfile(Path(native.__file__)),
        font_sha256=native.FONT_HASH,
        font_face=native.FACE,
        icu=subprocess.check_output(["uconv", "-V"], text=True).strip(),
        counts=counts,
        exclusions=dict(stats),
        unrenderable_codepoints=len(losses),
        split_checks="All retained families, example ink and ICU simplified example strings disjoint across splits.",
        tiles=len(tile_keys),
        codepoints=len(used),
        strips_png_replayed=replay,
        png_stream_sha256=pngs.hexdigest(),
        files=files,
        enough_dev=counts["dev"]["selected_heads"] >= 32,
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        attribution="English Wiktionary contributors, via Kaikki/Wiktextract; CC BY-SA 4.0. Adapted by selection, normalization and rasterization. Raw row 1-based, sense/example 0-based. https://en.wiktionary.org/wiki/Special:PageHistory/<headword>",
    )


@lru_cache
def _path(name):
    path = PUBLIC / name
    expected = json.loads(RECEIPT.read_bytes())["files"][name]
    if native.hashfile(path) != expected:
        raise ValueError(f"Invalid corpus release {name}")
    return path


@lru_cache
def _keys():
    return json.loads(_path("characters.json").read_bytes())


def readings():
    alternatives = defaultdict(list)
    for ch, key in _keys().items():
        alternatives[key].append(ch)
    return {k: tuple(sorted(v)) for k, v in alternatives.items()}


def palette():
    bank = {}
    with gzip.open(_path("tiles.bin.gz"), "rb") as f:
        for tile in iter(lambda: f.read(1024), b""):
            if len(tile) != 1024:
                raise ValueError("Partial tile")
            bank[digest_bytes(tile)] = tile
    if set(bank) != set(_keys().values()):
        raise ValueError("Tile and character inventories differ")
    return bank


def train():
    keys = _keys()
    for r in native.read_rows(_path("train.jsonl.gz")):
        yield {
            "id": r["id"],
            **{
                k: encode(r[k], keys) if r[k] else None
                for k in ("head", "example", "gloss", "translation")
            },
        }


def train_senses():
    keys = _keys()
    for r in native.read_rows(_path("train.senses.jsonl.gz")):
        yield dict(
            head=encode(r["head"], keys),
            candidates=tuple(encode(g, keys) for g in r["candidates"]),
        )


def _sources(part):
    keys = _keys()
    for r in native.read_rows(_path(part + ".sources.jsonl.gz")):
        r["head"] = encode(r["head_text"], keys)
        for v in r["examples"] + r["candidates"]:
            v["keys"] = encode(v["text"], keys)
        yield r


def dev_sources():
    yield from _sources("dev")


def test_sources():
    yield from _sources("test")


def dev_refs():
    yield from native.read_rows(_path("dev.references.jsonl.gz"))


def test_refs():
    yield from native.read_rows(_path("test.references.jsonl.gz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=DUMP)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / RECEIPT.name).exists():
        raise SystemExit(
            "Release exists; verify a rebuild in a new --output directory."
        )
    with TemporaryDirectory(dir=args.output) as tmp:
        dest = Path(tmp)
        receipt = run(args.dump, dest)
        (dest / RECEIPT.name).write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        for f in sorted(dest.iterdir(), key=lambda p: p.name == RECEIPT.name):
            f.replace(args.output / f.name)
    print(json.dumps(receipt["counts"]), flush=True)


if __name__ == "__main__":
    main()
