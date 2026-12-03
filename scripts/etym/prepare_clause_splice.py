"""Prepare the registered release-order WikiSplit corpus on one CPU.

samples(split) yields (id, source_words, (first_words, second_words)).
inputs(split) opens only the source bank and yields (id, source_words).
originals(split) reads authenticated release rows and yields (id, source_text,
(first_text, second_text)). Both splits use whitespace-delimited release tokens.
Run as a module, with --verify for an installed corpus or --restore to rebuild
the native banks from the public locators and the two original release files.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import fcntl
from functools import lru_cache
import gzip
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha
from scripts.etym.prepare_event_arguments import CELL, ROOT, WordTable

PUBLIC = ROOT / "references/evidence/clause_splice"
DATA = ROOT / "artifacts/clause_splice/data"
WIKI = ROOT / "data/wiki_split_source"
DISCO = ROOT / "artifacts/discofuse_paired_writer/data"
PROTOCOL = ROOT / "references/visual_clause_splice_protocol.md"
REGISTERED = "ceb4424b166bdc01dc63ed3f486c2a6fa5eab602be89da13ab21ddeeaf44236d"
REV = "80f5bddf42d1a68201b7b107ee4b8d86d82e9fde"
BLOB = {
    "train.tsv.zip": "96a849da444a62400d0e6063eb31acaf5316a5b1",
    "test.tsv": "1667b7055fc84bfc21a93657e498412982061f3d",
    "tune.tsv": "feb50fbc1196b6ee0515a57b9a294dbbbe31dddd",
    "validation.tsv": "939a76a23a7ba66bc2a48050a4d399bcab6866dc",
}
LIMIT = {"train": 65536, "test": 256}
BAND = 33075
COMPARATOR = ROOT / "artifacts/visual_clause_split/training/rows.jsonl.gz"
BAND_ROSTER = ROOT / "references/evidence/finite_subject_writer/held_sources.json"
DISC_HASH = "4af455aa29be725cda15a50f562933c2d23c96685b4ad4b527f9b763dba8c9bf"
PRIOR_PINS = {
    COMPARATOR: "e428d792942df058e275119aea9f89cfaf4df3f94ebc3ee1ad7897b37a8ee521",
    BAND_ROSTER: "266e1469e07715b58980e156847309503a48c9837fa430f637568df5fd2fb057",
    ROOT
    / "data/asset_valid/asset.valid.orig": "83dca90b5c53365a9c4a70222aed129c6df3c3f6b5da82ee94312e179b93fff1",
    ROOT
    / "datasets/ilm_etym/origin_revisions/en_wikisplit.jsonl.gz": "33ea3eb2ea3b97bb081c75d973fc62aaa32b0a553ef6fa2e9e5e20763afdd112",
    ROOT
    / "artifacts/visual_boundary_origins/inputs.json": "54cbe45e5e9c566ba7485ddf2265e78b62f1f58832efc0c4550f10dace42524c",
    ROOT
    / "artifacts/visual_boundary_origins/training_pairs.json": "67768033ef033d320865a4cb0c817ecc7e0d0cbbf0d398a8deacf272d9932ebf",
    ROOT
    / "artifacts/grounded_ink_eval/inputs/pages.json": "af2472e0a8822590a4525866e506eec767fc7cc2286e99196a276f8181261523",
    ROOT
    / "artifacts/attested_openings/inputs/pages.json": "b6b25ae94dd164ac5bb3918a15ec4c4274344aa12a1c9ba3e92e7a9c5326fb5b",
    ROOT
    / "references/evidence/subject_route/locators.jsonl.gz": "ec555e937f813f2854ea2becc75b61be8428daa7e8aa4165fac3e1368ab85164",
    ROOT
    / "references/evidence/optical_event_arguments/source_locators.jsonl.gz": "3c7612cacfd02db6f5ad5109087d718e8b69a2ba8f267e9aa30db64fb9a3d571",
}


def raw_path(name):
    if name == "test.tsv" and not (WIKI / name).exists():
        return DATA / name
    return WIKI / name


def pin_release(name):
    path = raw_path(name)
    size = path.stat().st_size
    blob = sha1(f"blob {size}\0".encode())
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            blob.update(chunk)
            digest.update(chunk)
    require(blob.hexdigest() == BLOB[name], f"Wrong WikiSplit Git blob {name}")
    return dict(git_blob=BLOB[name], sha256=digest.hexdigest(), bytes=size)


@contextmanager
def raw_stream(split):
    with ExitStack() as stack:
        if split == "train":
            z = stack.enter_context(ZipFile(raw_path("train.tsv.zip")))
            f = z.open("train.tsv")
        elif split == "test":
            f = raw_path("test.tsv").open("rb")
        else:
            raise ValueError(f"Unknown split {split!r}")
        yield stack.enter_context(f)


def parse(raw):
    source, sep, answers = raw.rstrip(b"\r\n").partition(b"\t")
    if not sep or b"\t" in answers:
        return None
    targets = tuple(s.strip() for s in answers.decode().split("<::::>"))
    return source.decode(), targets


class Unrenderable(ValueError):
    pass


def render(form):
    from scripts.natural_reason_data import word

    try:
        ink = word(form)
    except ValueError as exc:
        if not str(exc).startswith("No installed font contains "):
            raise
        raise Unrenderable from exc
    if len(ink) != len(form) * CELL or not ink:
        raise Unrenderable
    return ink


@lru_cache(None)
def word_digest(form):
    return sha256(render(form)).digest()


def text_ink(text):
    return sha256(b"".join(map(word_digest, text.split()))).digest()


def prior_sources():
    """Build exclusions from input-side releases, word palettes and source addresses."""
    import numpy as np

    pins = dict(PRIOR_PINS)
    pins[DISCO / "manifest.json"] = DISC_HASH
    require(
        sha(DISCO / "manifest.json") == DISC_HASH, "Changed DiscoFuse source manifest"
    )
    disco = read(DISCO / "manifest.json")
    pins.update(
        {
            DISCO / name: disco["files"][name]
            for name in ("words.jsonl", "glyphs.npy", "train.jsonl", "dev.jsonl")
        }
    )
    for path, expected in pins.items():
        require(sha(path) == expected, f"Changed prior input {path.name}")
    prior, coverage = {}, {}

    def add_texts(name, texts):
        keys = prior[name] = set()
        counts = coverage[name] = Counter()
        for text in texts:
            counts["source_rows"] += 1
            try:
                keys.add(text_ink(text))
            except Unrenderable:
                counts["unrenderable_source"] += 1
        counts["distinct_renderable"] = len(keys)

    def comparator_texts():
        with raw_stream("train") as raw, gzip.open(COMPARATOR) as locators:
            rows = enumerate(raw, 1)
            n = 0
            for n, record in enumerate(map(json.loads, locators), 1):
                for index, raw_row in rows:
                    if index == record["release_row"]:
                        break
                else:
                    raise ValueError("Missing comparator row")
                require(
                    n == record["rank"]
                    and sha256(raw_row.rstrip(b"\r\n")).hexdigest()
                    == record["row_sha256"],
                    "Comparator row identity mismatch",
                )
                yield raw_row.split(b"\t", 1)[0].decode()
            require(n == 100000, "Comparator denominator changed")

    add_texts("boundary_comparator_100k", comparator_texts())
    for name in ("tune.tsv", "validation.tsv"):
        with raw_path(name).open("rb") as stream:
            add_texts(
                "wikisplit_" + name, (r.split(b"\t", 1)[0].decode() for r in stream)
            )
    for path in PRIOR_PINS:
        name = str(path.relative_to(ROOT))
        if path.name == "asset.valid.orig":
            add_texts(name, path.read_text().splitlines())
        elif path.name == "en_wikisplit.jsonl.gz":
            with gzip.open(path) as f:
                add_texts(name, (r["source"] for r in map(json.loads, f)))
        elif path.name in ("inputs.json", "training_pairs.json", "pages.json"):
            add_texts(name, (r["source"] for r in read(path)))
        elif path.name.endswith("locators.jsonl.gz") and path != COMPARATOR:
            with gzip.open(path) as f:
                keys = [bytes.fromhex(r["ink_sha256"]) for r in map(json.loads, f)]
            prior[name] = set(keys)
            coverage[name] = dict(
                source_rows=len(keys), distinct_renderable=len(prior[name])
            )

    tiles = [g.tobytes() for g in np.load(DISCO / "glyphs.npy", allow_pickle=False)]
    with (DISCO / "words.jsonl").open() as f:
        hashes = [
            sha256(b"".join(tiles[g] for g in word)).digest()
            for word in map(json.loads, f)
        ]

    def old_ink(ids):
        return sha256(b"".join(map(hashes.__getitem__, ids))).digest()

    roster = {r["family"]: r["src"] for r in read(BAND_ROSTER)["sources"]}
    band = old_ink(roster[BAND])
    found = set()
    for part in ("train", "dev"):
        name = "discofuse_" + part + "_originals_and_twins"
        keys = prior[name] = set()
        pairs = 0
        with (DISCO / (part + ".jsonl")).open("rb") as stream:
            for row in map(json.loads, stream):
                if row["id"] in roster:
                    require(roster[row["id"]] == row["src"], "Changed held source")
                    found.add(row["id"])
                keys.update((old_ink(row["src"]), old_ink(row["twin_src"])))
                pairs += 1
        require(pairs == disco[part + "_pairs"], "Incomplete prior paired corpus")
        coverage[name] = dict(pairs=pairs, distinct_renderable=len(keys))
    require(found == set(roster) and len(found) == 32, "Incomplete band panel")
    return (
        prior,
        band,
        dict(
            files={str(p.relative_to(ROOT)): h for p, h in pins.items()},
            coverage=coverage,
            band_family=BAND,
            band_ink_sha256=band.hex(),
        ),
    )


def scan(split, limit, exclusions, counts, overlaps):
    seen = set()
    with raw_stream(split) as stream:
        for row, raw in enumerate(stream, 1):
            offset = stream.tell() - len(raw)
            counts["examined"] += 1
            parsed = parse(raw)
            if parsed is None:
                counts["malformed"] += 1
                continue
            source, targets = parsed
            if len(targets) != 2:
                counts["target_count"] += 1
                continue
            if not 4 <= len(source.split()) <= 80:
                counts["source_length"] += 1
                continue
            if not all(1 <= len(t.split()) <= 100 for t in targets):
                counts["target_length"] += 1
                continue
            try:
                key = text_ink(source)
                target_inks = [text_ink(t).hex() for t in targets]
            except Unrenderable:
                counts["unrenderable"] += 1
                continue
            hits = [name for name, keys in exclusions.items() if key in keys]
            overlaps.update(hits)
            if hits:
                counts["excluded_prior"] += 1
                continue
            if key in seen:
                counts["duplicate_admitted_source"] += 1
                continue
            seen.add(key)
            counts["admitted"] += 1
            loc = dict(
                id=f"wikisplit/{split}/{row}",
                row=row,
                offset=offset,
                length=len(raw),
                row_sha256=sha256(raw).hexdigest(),
                source_ink=key.hex(),
                target_inks=target_inks,
            )
            yield loc, source, targets
            if len(seen) == limit:
                break
    require(
        len(seen) == limit and sum(counts.values()) == 2 * counts["examined"],
        f"Incomplete {split} admission",
    )


def released_rows(split, locpath):
    """Seek forward in the original release independently of the optical archives."""
    with gzip.open(locpath) as locs, raw_stream(split) as f:
        last_row = 0
        for loc in map(json.loads, locs):
            require(
                loc["row"] > last_row
                and loc["id"] == f"wikisplit/{split}/{loc['row']}"
                and loc["offset"] >= f.tell(),
                "Unordered release locator",
            )
            for _ in range(last_row + 1, loc["row"]):
                next(f)
            require(f.tell() == loc["offset"], "Release row and byte offset disagree")
            last_row = loc["row"]
            raw = f.readline()
            require(len(raw) == loc["length"], "Release row length differs")
            require(
                sha256(raw).hexdigest() == loc["row_sha256"], "Changed original row"
            )
            source, targets = parse(raw)
            require(len(targets) == 2, "Wrong original target count")
            yield loc, source, targets


def write_banks(folder, split, rows):
    tables = [WordTable(render), WordTable(render)]
    sources, answers = [], []
    for loc, source, targets in rows:
        sid = loc["id"]
        sources.append([sid, [tables[0].encode(w) for w in source.split()]])
        answers.append(
            [sid, [[tables[1].encode(w) for w in t.split()] for t in targets]]
        )
    for part, table, records in zip(
        ("sources", "targets"), tables, (sources, answers), strict=True
    ):
        table.archive(folder / f"{split}.{part}.zip", records)


def bank(directory, split, part):
    with ZipFile(directory / f"{split}.{part}.zip") as z:
        raw = z.read("glyphs.bin")
        tiles = [raw[i : i + CELL] for i in range(0, len(raw), CELL)]
        with z.open("words.jsonl") as f:
            vocab = [tuple(ids) for ids in map(json.loads, f)]

        @lru_cache(8192)
        def decode(index):
            return b"".join(tiles[g] for g in vocab[index])

        try:
            with z.open("sentences.jsonl") as f:
                for sid, record in map(json.loads, f):
                    if part == "sources":
                        yield sid, tuple(map(decode, record))
                    else:
                        left, right = record
                        yield sid, (tuple(map(decode, left)), tuple(map(decode, right)))
        finally:
            decode.cache_clear()


def native(directory, split):
    for (sid, source), (tid, targets) in zip(
        bank(directory, split, "sources"),
        bank(directory, split, "targets"),
        strict=True,
    ):
        require(sid == tid, "Source and target bank IDs disagree")
        yield sid, source, targets


def check_split(split):
    if split not in LIMIT:
        raise ValueError(f"Unknown split {split!r}")


def inputs(split):
    check_split(split)
    yield from bank(DATA, split, "sources")


def samples(split):
    check_split(split)
    yield from native(DATA, split)


def originals(split):
    check_split(split)
    for loc, source, targets in released_rows(
        split, PUBLIC / f"{split}.locators.jsonl.gz"
    ):
        yield loc["id"], source, targets


def audit(directory, split, locpath):
    checked = 0
    keys = set()
    for (sid, page, answers), (loc, source, targets) in zip(
        native(directory, split), released_rows(split, locpath), strict=True
    ):
        require(
            sid == loc["id"]
            and page == tuple(render(w) for w in source.split())
            and all(
                actual == tuple(render(w) for w in text.split())
                for actual, text in zip(answers, targets, strict=True)
            ),
            "Native words differ from original text",
        )
        key = text_ink(source)
        require(
            key not in keys
            and key.hex() == loc["source_ink"]
            and [text_ink(t).hex() for t in targets] == loc["target_inks"],
            "Incorrect ink binding",
        )
        keys.add(key)
        checked += 1
    require(checked == LIMIT[split], "Source audit count differs")
    return keys


def run(mode):
    from scripts.natural_reason_data import FONTS

    start = monotonic()
    require(sha(PROTOCOL) == REGISTERED, "Changed registration")
    DATA.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with (DATA / ".lock").open("a") as lock, TemporaryDirectory(dir=DATA) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(tmp)
        receipt_path = PUBLIC / "preparation.json"
        previous = read(receipt_path) if receipt_path.exists() else None
        files = {
            name: pin_release(name)
            for name in (BLOB if mode == "build" else ("train.tsv.zip", "test.tsv"))
        }
        if mode == "build":
            prior, band, history = prior_sources()
            sources = dict(
                revision=REV,
                tree="https://github.com/google-research-datasets/wiki-split/tree/"
                + REV,
                files=files,
                historical_sources=history,
                attribution="English text by Wikipedia contributors. Jan Botha and colleagues compiled WikiSplit from Wikipedia revision histories. ILM selected the rows and rendered the word images. CC BY-SA 4.0; third-party material as is.",
                license_url="https://creativecommons.org/licenses/by-sa/4.0/",
                acquisition="Reuse data/wiki_split_source files. For any missing release file retrieve its exact name from https://raw.githubusercontent.com/google-research-datasets/wiki-split/"
                + REV
                + "/ and verify its Git blob. test.tsv may also be placed under artifacts/clause_splice/data.",
                exposure="The earlier visual_clause_split_protocol.md used tune and reserved official test for that trial. No earlier use of official test was identified in the searched project protocols, data operators or cached WikiSplit inputs. Public releases and unaudited external pretraining prevent a universal non-exposure claim.",
                exclusion_scope="Held sources checked by exact native word sequence against this training split, the earlier 100,000-row fitted WikiSplit roster, full WikiSplit tune and validation, ASSET validation, earlier naming/transfer inputs, both earlier UD event rosters, and prepared DiscoFuse train/dev originals and twins (including both later 32-page reviews, the band page and the paired training reviews). Retokenized or paraphrased families and unrecorded exposures can escape exact equality.",
            )
            save(stage / "sources.json", sources)
        else:
            require(
                previous and sha(PUBLIC / "sources.json") == previous["sources_sha256"],
                "Missing or changed source receipt",
            )
            sources = read(PUBLIC / "sources.json")
            require(
                all(sources["files"][n] == v for n, v in files.items()),
                "Release differs from receipt",
            )

        stats, banks, locators = {}, {}, {}
        training = set()
        for split in LIMIT:
            name = f"{split}.locators.jsonl.gz"
            locpath = stage / name if mode == "build" else PUBLIC / name
            if mode == "build":
                excluded = (
                    {"band": {band}}
                    if split == "train"
                    else {"current_train": training, **prior}
                )
                counts, overlaps = Counter(), Counter(dict.fromkeys(excluded, 0))
                with packed(locpath) as out:

                    def capture():
                        for loc, source, targets in scan(
                            split, LIMIT[split], excluded, counts, overlaps
                        ):
                            out.write(line(loc))
                            yield loc, source, targets

                    write_banks(stage, split, capture())
                stats[split] = dict(counts=counts, matching_prior_sets=overlaps)
            elif mode == "restore":
                write_banks(stage, split, released_rows(split, locpath))
            locators[name] = sha(locpath)
            directory = DATA if mode == "verify" else stage
            for part in ("sources", "targets"):
                filename = f"{split}.{part}.zip"
                banks[filename] = sha(directory / filename)
            keys = audit(directory, split, locpath)
            if split == "train":
                training = keys
            else:
                require(training.isdisjoint(keys), "Cross-split native source overlap")
                if mode == "build":
                    require(
                        all(keys.isdisjoint(old) for old in prior.values()),
                        "Held source in previous corpus",
                    )
            print(
                f"{split}: {len(keys)} native sources and both targets verified",
                flush=True,
            )
        result = dict(
            protocol_sha256=REGISTERED,
            protocol_commit="0f46f791",
            code_sha256=sha(Path(__file__)),
            renderer_sha256={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    ROOT / "scripts/natural_reason_data.py",
                    ROOT / "scripts/etym/dictionary_stream.py",
                    ROOT / "scripts/etym/dictionary_parts.py",
                    ROOT / "scripts/etym/prepare_event_arguments.py",
                ]
            },
            primary_font_sha256=sha(FONTS[0]),
            sources_sha256=sha((stage if mode == "build" else PUBLIC) / "sources.json"),
            banks_sha256=banks,
            locators_sha256=locators,
            by_split=stats if mode == "build" else previous["by_split"],
            indexing="WikiSplit release row starts at one. Offsets and lengths in bytes of the uncompressed member or file include the original line ending. SHA-256 binds the raw row and each sentence's ordered, concatenated 32-byte native word digests. Each word is consecutive row-major 32 by 32 uint8 glyphs. Release whitespace separates words; preserve punctuation and case. Exclude tokens with invisible or unavailable glyphs.",
            evaluation="All IDs in test.locators.jsonl.gz are reserved for this fixed evaluation, then quarantined as development. Freeze parameters before scoring; no changes from these outcomes. Use inputs('test') for inference; target banks and originals('test') are for independent evaluation.",
            rebuild="python -m scripts.etym.prepare_clause_splice --restore reconstructs the four private archives from official train.tsv.zip, test.tsv and public locators. --verify replays all native examples against the original rows.",
        )
        if previous:
            require(
                result == {k: v for k, v in previous.items() if k != "resources"},
                "Reproduction differs from receipt",
            )
        if mode == "build" and not previous:
            result["resources"] = dict(
                cpu_cores=len(os.sched_getaffinity(0)),
                gpu_used=False,
                seconds=monotonic() - start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
            )
            require(
                result["resources"]["peak_rss_bytes"] <= 4 * 1024**3,
                "Preparation exceeded 4 GiB",
            )
            save(stage / "preparation.json", result)
        if mode != "verify":
            for name in banks:
                (stage / name).replace(DATA / name)
        if mode == "build":
            for name in (*locators, "sources.json"):
                (stage / name).replace(PUBLIC / name)
            if not previous:
                (stage / "preparation.json").replace(receipt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    resource.setrlimit(resource.RLIMIT_CPU, (1200, 1205))
    run("verify" if args.verify else "restore" if args.restore else "build")
