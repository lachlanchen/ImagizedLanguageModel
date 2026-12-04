"""Build and read the licensed bilingual TRAIN stream and its fixed teacher probes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import pyarrow.parquet as pq

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
OUT = ROOT / "references/evidence/bilingual_sentence_supervision"
PROTOCOL = ROOT / "references/bilingual_sentence_supervision_protocol.md"
SOURCE = {
    "tatoeba": ROOT / "artifacts/ordered_translation_v1/train.json",
    "kaikki": data.PUBLIC / "train.jsonl.gz",
    "paws_en": ROOT / "data/raw/paws-x-en-zh/en-train.parquet",
    "paws_zh": ROOT / "data/raw/paws-x-en-zh/zh-train.parquet",
    "opus": ROOT / "data/raw/opus100-en-zh/train.parquet",
}
HASHES = {
    "tatoeba": "8d9f963308837d5f1219b5c58af34617c6ee83d8456187de68e5dc0a85494ecd",
    "kaikki": "17c6a5068707a04870137c09f3097a1762eaf7a026fc24add31d515239dae173",
    "paws_en": "0de6e8a4ba4bd88ee79c883349d112ec1ca85cda78726b59c215fab5849e49f3",
    "paws_zh": "87aa77e8c763193c40b7ddf38c0cad5b35550f5186e5922bd2a6c631bc73ce0e",
    "opus": "e48b522a92493526c39bb9417a5ece77cf406b07c59797bc652072b296914dd9",
}
DOMAINS = ("tatoeba", "kaikki", "paws")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(b):
    return sha256(b).hexdigest()


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def json_rows(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(
        fileobj=raw, mode="wb", mtime=0, compresslevel=5, filename=""
    ) as gz:
        for row in rows:
            gz.write(data.native.line(row))


def auth(names):
    for name in names:
        require(
            data.native.hashfile(SOURCE[name]) == HASHES[name],
            "Changed " + name + " TRAIN edition",
        )


@dataclass(slots=True, frozen=True)
class Pair:
    domain: str
    id: str
    zh: str
    en: str
    family: str
    address: str
    credit: str
    head: str = ""
    gloss: str = ""


def originals():
    """TRAIN only. Preserve source record IDs, declared family and available credit."""
    auth(("tatoeba", "kaikki", "paws_en", "paws_zh"))
    for i, r in enumerate(json.loads(SOURCE["tatoeba"].read_bytes())):
        en, zh = r["text"]
        yield Pair(
            "tatoeba",
            f"tatoeba/{i}",
            data.clean(zh),
            data.clean(en),
            r["family"],
            str(i),
            r["credit"],
        )
    for r in data.native.read_rows(SOURCE["kaikki"]):
        yield Pair(
            "kaikki",
            "kaikki/" + r["id"],
            r["example"],
            r["translation"] or "",
            r["family"],
            "/".join(map(str, r["loc"])),
            "English Wiktionary contributors",
            r["head"],
            r["gloss"],
        )

    def paws(lang):
        rows = pq.read_table(
            SOURCE["paws_" + lang],
            columns=["id", "sentence1", "sentence2"],
            use_threads=False,
        ).to_pylist()
        indexed = {str(r["id"]): r for r in rows}
        require(len(rows) == len(indexed), "Duplicate PAWS-X " + lang + " ID")
        return indexed

    en, zh = paws("en"), paws("zh")
    require(en.keys() == zh.keys(), "Unaligned PAWS-X TRAIN IDs")
    for rid, r in en.items():
        for side in ("sentence1", "sentence2"):
            yield Pair(
                "paws",
                f"paws/{rid}/{side}",
                data.clean(zh[rid][side]),
                data.clean(r[side]),
                rid,
                rid + "/" + side,
                "Google LLC; PAWS-Wiki/PAWS-X",
            )


def english_key(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum()
    )


def chinese_keys(strings):
    cleaned = [unicodedata.normalize("NFKC", data.clean(s)).casefold() for s in strings]
    mapped = (
        subprocess.run(
            ["uconv", "-x", "Traditional-Simplified"],
            input=("\n".join(cleaned) + "\n").encode(),
            stdout=subprocess.PIPE,
            check=True,
        )
        .stdout.decode()
        .split("\n")
    )
    require(len(mapped) == len(cleaned) + 1 and mapped[-1] == "", "ICU row alignment")
    return [english_key(s) for s in mapped[:-1]]


def eligibility(p):
    if not p.en:
        return "no_translation"
    if not (2 <= len(p.zh) <= 128 and 3 <= len(p.en) <= 192):
        return "length"
    if (
        len(data.HAN.findall(p.zh)) < 2
        or data.HAN.search(p.en)
        or len(re.findall("[A-Za-z]+", p.en)) < 2
    ):
        return "script"
    return "eligible"


class Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.first = {}

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, fields):
        for field in fields:
            j = self.first.setdefault(field, i)
            a, b = self.root(i), self.root(j)
            self.parent[max(a, b)] = min(a, b)


def fingerprints(s, tiles):
    return digest(b"".join(tiles[c] for c in s))


def rank(prefix, s):
    return digest((prefix + s).encode())


def select_probes(ledger, pairs, tiles):
    zh_degree = Counter(r["zh_ink"] for r in ledger)
    en_degree = Counter(r["en_ink"] for r in ledger)
    easy = {}
    for domain in DOMAINS:
        ranked = sorted(
            (r for r in ledger if r["domain"] == domain),
            key=lambda r: (rank("bilingual-sentence-pilot-v1|", r["id"]), r["id"]),
        )
        selected = []
        seen = set()
        for r in ranked:
            if (
                zh_degree[r["zh_ink"]] == en_degree[r["en_ink"]] == 1
                and r["component"] not in seen
            ):
                seen.add(r["component"])
                selected.append(r["id"])
                if len(selected) == 32:
                    break
        require(len(selected) == 32, "Incomplete general pilot")
        easy[domain] = selected

    by_head = defaultdict(list)
    for r in ledger:
        if r["domain"] == "kaikki":
            p = pairs[r["id"]]
            by_head[fingerprints(p.head, tiles)].append(r)
    hard = []
    used_families = set()

    def head_rank(h):
        return rank("bilingual-sense-head-v1|", h), h

    for h in sorted(by_head, key=head_rank):
        ranked = sorted(
            by_head[h],
            key=lambda r: (
                rank("bilingual-sense-row-v1|", r["id"].removeprefix("kaikki/")),
                r["id"],
            ),
        )
        selected = None
        for i, r in enumerate(ranked):
            p = pairs[r["id"]]
            if p.family in used_families:
                continue
            for s in ranked[i + 1 :]:
                q = pairs[s["id"]]
                if (
                    p.family == q.family
                    and r["zh_ink"] != s["zh_ink"]
                    and r["en_ink"] != s["en_ink"]
                    and fingerprints(p.gloss, tiles) != fingerprints(q.gloss, tiles)
                ):
                    selected = (r, s)
                    break
            if selected:
                break
        if selected:
            ids = [s["id"] for s in selected]
            used_families.add(pairs[ids[0]].family)
            hard.append(
                dict(
                    head=h,
                    ids=ids,
                    gloss_ink=[fingerprints(pairs[k].gloss, tiles) for k in ids],
                )
            )
            if len(hard) == 64:
                break
    require(len(hard) == 64, "Incomplete sense pilot")
    return dict(general=easy, same_head=hard)


def census_opus(zn, en, pair_keys):
    auth(("opus",))
    zh_seen, en_seen = set(), set()
    stats = Counter()
    file = pq.ParquetFile(SOURCE["opus"])
    require(file.schema.names == ["en", "zh"], "Unexpected OPUS schema")
    for batch in file.iter_batches(batch_size=8192, use_threads=False):
        sides = batch.column(0).to_pylist()
        zh = chinese_keys([r["zh"] for r in sides])
        for a, r in zip(zh, sides, strict=True):
            b = english_key(r["en"])
            stats["train_rows"] += 1
            if not a or not b:
                continue
            a, b = sha256(a.encode()).digest(), sha256(b.encode()).digest()
            zh_seen.add(a)
            en_seen.add(b)
            stats["both_nonempty_normalized"] += 1
            stats["zh_also_in_licensed_stream"] += a in zn
            stats["en_also_in_licensed_stream"] += b in en
            stats["paired_both_in_licensed_stream"] += (a, b) in pair_keys
    return dict(
        counts=stats,
        distinct_normalized_zh=len(zh_seen),
        distinct_normalized_en=len(en_seen),
        distinct_zh_shared=len(zh_seen & zn),
        distinct_en_shared=len(en_seen & en),
        fields=file.schema.names,
    )


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = list(originals())
    reasons = {d: Counter() for d in DOMAINS}
    candidates = []
    for p in pairs:
        reason = eligibility(p)
        reasons[p.domain][reason] += 1
        if reason == "eligible":
            candidates.append(p)
    charset = {c for p in candidates for s in (p.zh, p.en, p.head, p.gloss) for c in s}
    require(
        data.native.hashfile(data.native.FONT) == data.native.FONT_HASH,
        "Changed native font",
    )
    keys, _, losses = data.charset_bank(charset)
    tiles = {ch: bytes.fromhex(k) for ch, k in keys.items()}
    rows = []
    components = Components(len(candidates))
    normalized = {}
    for start in range(0, len(candidates), 8192):
        section = candidates[start : start + 8192]
        normalized.update(
            zip(
                (p.zh for p in section),
                chinese_keys([p.zh for p in section]),
                strict=True,
            )
        )
    for i, p in enumerate(candidates):
        if not all(c in keys for c in p.zh + p.en):
            reasons[p.domain]["unsupported_native"] += 1
            continue
        z, e = fingerprints(p.zh, tiles), fingerprints(p.en, tiles)
        zn, en = digest(normalized[p.zh].encode()), digest(english_key(p.en).encode())
        f = digest((p.domain + "/" + p.family).encode())
        components.join(
            i,
            [
                ("family", f),
                ("zh_ink", z),
                ("en_ink", e),
                ("zh_norm", zn),
                ("en_norm", en),
            ],
        )
        rows.append(
            (
                i,
                dict(
                    id=p.id,
                    domain=p.domain,
                    address=p.address,
                    source_family=f,
                    zh_ink=z,
                    en_ink=e,
                    zh_norm=zn,
                    en_norm=en,
                ),
            )
        )
    unique = set()
    ledger = []
    for i, r in rows:
        tag = (r["zh_ink"], r["en_ink"])
        if tag in unique:
            reasons[r["domain"]]["duplicate_native_pair"] += 1
            continue
        r["component"] = candidates[components.root(i)].id
        unique.add(tag)
        reasons[r["domain"]]["released"] += 1
        ledger.append(r)
    ids = {p.id: p for p in candidates}
    require(len(ids) == len(candidates), "Duplicate stable source ID")
    probes = select_probes(ledger, ids, tiles)
    counts = {}
    for domain in (*DOMAINS, "all"):
        part = [r for r in ledger if domain == "all" or r["domain"] == domain]
        z = Counter(r["zh_ink"] for r in part)
        e = Counter(r["en_ink"] for r in part)
        counts[domain] = dict(
            pairs=len(part),
            zh_native=len(z),
            en_native=len(e),
            zh_normalized=len({r["zh_norm"] for r in part}),
            en_normalized=len({r["en_norm"] for r in part}),
            source_families=len({r["source_family"] for r in part}),
            joined_components=len({r["component"] for r in part}),
            multiple_en_for_zh=sum(v > 1 for v in z.values()),
            multiple_zh_for_en=sum(v > 1 for v in e.values()),
            max_en_degree=max(z.values()),
            max_zh_degree=max(e.values()),
        )
    print("Native stream", counts["all"], flush=True)
    normalized_pairs = {
        (bytes.fromhex(r["zh_norm"]), bytes.fromhex(r["en_norm"])) for r in ledger
    }
    opus = census_opus(
        {a for a, _ in normalized_pairs},
        {b for _, b in normalized_pairs},
        normalized_pairs,
    )
    print("OPUS separate inventory", opus, flush=True)
    json_rows(OUT / "train.jsonl.gz", ledger)
    dump(OUT / "probes.json", probes)
    dump(OUT / "characters.json", keys)
    receipt = dict(
        input_sha256=HASHES,
        protocol_sha256=data.native.hashfile(PROTOCOL),
        builder_sha256=data.native.hashfile(Path(__file__)),
        files={
            n: data.native.hashfile(OUT / n)
            for n in ("train.jsonl.gz", "probes.json", "characters.json")
        },
        renderer_sha256=data.native.hashfile(Path(data.native.__file__)),
        font_sha256=data.native.FONT_HASH,
        icu=subprocess.check_output(["uconv", "-V"], text=True).strip(),
        raw_rows=dict(Counter(p.domain for p in pairs)),
        screening=reasons,
        counts=counts,
        unrenderable_codepoints=len(losses),
        opus_inventory=opus,
        availability_pass=counts["all"]["pairs"] >= 60000
        and counts["tatoeba"]["pairs"] + counts["kaikki"]["pairs"] >= 20000,
    )
    dump(OUT / "preparation.json", receipt)
    print("Preparation", data.native.hashfile(OUT / "preparation.json"))


def train():
    """Yield (Pair, address record) in the released order, reading only TRAIN."""
    receipt = json.loads((OUT / "preparation.json").read_bytes())
    path = OUT / "train.jsonl.gz"
    require(
        data.native.hashfile(path) == receipt["files"][path.name],
        "Changed locator file",
    )
    selected = iter(data.native.read_rows(path))
    wanted = next(selected, None)
    for p in originals():
        if wanted and p.id == wanted["id"]:
            yield p, wanted
            wanted = next(selected, None)
    require(wanted is None, "Unresolved TRAIN locator")


def native_palette():
    mapping = json.loads((OUT / "characters.json").read_bytes())
    keys, bank, _ = data.charset_bank(mapping.keys())
    require(keys == mapping, "Changed physical tile mapping")
    return keys, bank


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
