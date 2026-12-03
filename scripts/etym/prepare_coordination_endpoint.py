"""Prepare source-only DiscoFuse coordination pages. inputs() needs only the sealed source bank."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile
import fcntl
import gzip
import json
import os
import resource

from scripts.etym import prepare_opening_choice as prior
from scripts.etym.audit_discourse_coverage import (
    ZIP,
    line,
    packed,
    read,
    require,
    save,
    sha,
)
from scripts.etym.prepare_event_arguments import RAW, WordTable

old = prior.old
ROOT = old.ROOT
PUBLIC = ROOT / "references/evidence/coordination_endpoint/data"
WORK = ROOT / "artifacts/coordination_endpoint/data"
PROTOCOL = ROOT / "references/visual_coordination_endpoint_protocol.md"
PROTOCOL_SHA = "e3ff4972bf8ee3e4a369bc98b51b7763688b8187f6cdcb54fbeb89419d198a3a"
OPENING_SHA = "b9d18f07af1b18d29e457a4541546f0555840aee098c399f532b0e89a6e1bbe0"
ROUTING = ROOT / "references/evidence/opening_choice_routing"
ROUTING_SHA = "9f5574823eb68faba217ec76491dc358472f94f28fbac49c883d4a6379814b85"
MEMBER = "discofuse_v1/wikipedia/dev.tsv"
LOC = "source_roster.jsonl.gz"
BANK = "dev.sources.zip"
N = 512


def prior_wiki_sources(split, locpath):
    with old.raw_stream(split) as stream:
        for loc in prior.records(locpath):
            stream.seek(loc["offset"])
            raw = stream.read(loc["length"])
            require(
                sha256(raw).hexdigest() == loc["row_sha256"], "Prior WikiSplit locator"
            )
            yield raw[: raw.index(b"\t")].decode()


def ud_sources(path):
    with ExitStack() as stack:
        handles = {}
        for loc in prior.records(path):
            name = loc["file"]
            if name not in handles:
                handles[name] = stack.enter_context((RAW / name).open("rb"))
            stream = handles[name]
            stream.seek(loc["offset"])
            raw = stream.read(loc["length"])
            require(sha256(raw).hexdigest() == loc["sha256"], "Prior UD locator")
            yield " ".join(
                fields[1]
                for row in raw.decode().splitlines()
                if (fields := row.split("\t", 2))[0].isdigit()
            )


def exclusions():
    """Rebuild prior exposure keys from source projections and authenticate population sizes."""
    receipt = prior.PUBLIC / "preparation.json"
    require(
        sha(receipt) == OPENING_SHA and sha(ROUTING / "freeze.json") == ROUTING_SHA,
        "Prior source registration changed",
    )
    prep, routing = read(receipt), read(ROUTING / "freeze.json")
    for name, h in (prep["dependency_sha256"] | prep["renderer_sha256"]).items():
        require(sha(ROOT / name) == h, f"Prior dependency changed: {name}")
    from scripts.etym.dictionary_parts import FONTS

    require(sha(FONTS[0]) == prep["primary_font_sha256"], "Changed source font")
    for name, obj in prep["release_files"].items():
        require(old.pin_release(name) == obj, "Prior WikiSplit release changed")
    inks, band, provenance = old.prior_sources()
    require(
        provenance == read(old.PUBLIC / "sources.json")["historical_sources"],
        "Prior ink roster",
    )
    inks["development_band"] = {band}
    norms = {}

    def add(name, texts, also_ink=False):
        norms[name] = set()
        if also_ink:
            inks[name] = set()
        for text in texts:
            norms[name].add(prior.normalized(text))
            if also_ink:
                try:
                    inks[name].add(old.text_ink(text))
                except old.Unrenderable:
                    pass

    # Boundary comparator's registered rows also form the routing audit's consumed train prefix.
    prefix = "consumed_wikisplit_prefix"
    norms[prefix], inks[prefix], norms["boundary_comparator_100k"] = set(), set(), set()
    with old.raw_stream("train") as stream, gzip.open(old.COMPARATOR) as comp:
        record = next(map(json.loads, comp))
        for number, raw in enumerate(
            islice(stream, routing["roster"]["start_after"]), 1
        ):
            text = raw[: raw.index(b"\t")].decode()
            norm = prior.normalized(text)
            norms[prefix].add(norm)
            if 4 <= len(text.split()) <= 80:
                try:
                    inks[prefix].add(old.text_ink(text))
                except old.Unrenderable:
                    pass
            if record and record["release_row"] == number:
                require(
                    sha256(raw.rstrip(b"\r\n")).hexdigest() == record["row_sha256"],
                    "Boundary row",
                )
                norms["boundary_comparator_100k"].add(norm)
                record = next(map(json.loads, comp), None)
        require(record is None, "Incomplete boundary rows")
    for name in ("tune.tsv", "validation.tsv"):
        with old.raw_path(name).open("rb") as stream:
            add(
                "wikisplit_" + name,
                (raw[: raw.index(b"\t")].decode() for raw in stream),
            )
    for path in old.PRIOR_PINS:
        name = str(path.relative_to(ROOT))
        if path.name == "asset.valid.orig":
            add(name, path.read_text().splitlines())
        elif path.name == "en_wikisplit.jsonl.gz":
            add(name, (r["source"] for r in prior.records(path)))
        elif path.name in ("inputs.json", "training_pairs.json", "pages.json"):
            add(name, (r["source"] for r in read(path)))
        elif path.name.endswith("locators.jsonl.gz"):
            add(name, ud_sources(path))

    disco = read(old.DISCO / "manifest.json")
    norms["development_band"] = set()
    for split in ("train", "dev"):
        path = old.DISCO / (split + ".locators.jsonl.gz")
        require(sha(path) == disco["files"][path.name], "DiscoFuse locators")
        pairs = norms["discofuse_" + split + "_originals_and_twins"] = set()
        for loc in prior.records(path):
            pairs.update((bytes.fromhex(loc[5]), bytes.fromhex(loc[6])))
            if loc[0] == old.BAND:
                norms["development_band"].add(bytes.fromhex(loc[5]))
    optical = prior.STAGE_ZERO / "roster.tsv.gz"
    require(
        sha(optical)
        == read(prior.STAGE_ZERO / "freeze.json")["private_files"][optical.name],
        "Optical source binding",
    )
    with gzip.open(optical) as stream:
        next(stream)
        add(
            "discofuse_100k_optical_census",
            (row[: row.index(b"\t")].decode() for row in stream),
            True,
        )
    for split in ("train", "test"):
        name = "prior_clause_splice_" + split
        path = old.PUBLIC / (split + ".locators.jsonl.gz")
        require(
            sha(path) == prep["prior_locators_sha256"][path.name], "Prior splice roster"
        )
        inks[name] = {bytes.fromhex(loc["source_ink"]) for loc in prior.records(path)}
        add(name, prior_wiki_sources(split, path))
    for name, path, bound in (
        (
            "released_opening_choice_test",
            prior.PUBLIC / prior.LOC,
            prep["locators_sha256"],
        ),
        (
            "writer_routing_sources",
            ROUTING / "predictions.jsonl.gz",
            routing["files"]["predictions.jsonl.gz"],
        ),
    ):
        require(sha(path) == bound, "Prior frozen source ledger")
        inks[name], norms[name] = set(), set()
        for loc in prior.records(path):
            inks[name].add(bytes.fromhex(loc["source_ink"]))
            norms[name].add(bytes.fromhex(loc["normalized_source_sha256"]))

    sizes = {
        name: dict(ink=len(ink), normalized=len(norms[name]))
        for name, ink in inks.items()
    }
    expected = dict(prep["selection"]["distinct_prior"])
    pe = routing["roster"]["exclusions"][prefix]
    expected[prefix] = dict(ink=pe["native"], normalized=pe["normalized"])
    for name, count in (
        ("released_opening_choice_test", 256),
        ("writer_routing_sources", 1024),
    ):
        expected[name] = dict(ink=count, normalized=count)
    require(
        sizes == expected and inks.keys() == norms.keys(),
        "Incomplete historical populations",
    )
    return inks, norms, sizes


def source_fields(raw):
    """The rest of the row is opaque, including its encoding and column count."""
    a = raw.find(b"\t")
    b = raw.find(b"\t", a + 1)
    if a < 0 or b < 0:
        raise ValueError("Missing TSV source field delimiter")
    return raw[:a].decode(), raw[a + 1 : b].decode()


def select(stream, after, limit, inks, norms, ink_of):
    header = stream.readline()
    require(
        source_fields(header)
        == ("coherent_first_sentence", "coherent_second_sentence"),
        "TSV header",
    )
    prefix = "consumed_discofuse_dev_prefix"
    inks[prefix], norms[prefix] = set(), set()
    seen_ink, seen_norm = set(), set()
    selected, rejected = [], []
    counts = Counter()
    for number, raw in enumerate(stream, 1):
        address = dict(row=number, offset=stream.tell() - len(raw), length=len(raw))
        text, other = source_fields(raw)
        forms = text.split()
        if number <= after:
            if forms and not other.strip():
                norms[prefix].add(prior.normalized(text))
                if 4 <= len(forms) <= 96 and max(map(len, forms)) <= 48:
                    try:
                        inks[prefix].add(ink_of(text))
                    except old.Unrenderable:
                        pass
            continue
        reason, matches = None, {}
        if other.strip():
            reason = "two_sources"
        elif not 4 <= len(forms) <= 96:
            reason = "source_length"
        elif max(map(len, forms)) > 48:
            reason = "source_word_width"
        else:
            try:
                ink = ink_of(text)
            except old.Unrenderable:
                reason = "unrenderable_source"
        if reason is None:
            norm = prior.normalized(text)
            matches = {
                name: match
                for name in inks
                if (
                    match := [
                        key
                        for key, found in (
                            ("ink", ink in inks[name]),
                            ("normalized", norm in norms[name]),
                        )
                        if found
                    ]
                )
            }
            if matches:
                reason = "prior_overlap"
            elif ink in seen_ink or norm in seen_norm:
                reason = "within_roster_duplicate"
            else:
                seen_ink.add(ink)
                seen_norm.add(norm)
                loc = dict(
                    id=f"discofuse/wikipedia/dev/{number}",
                    **address,
                    source_text_sha256=sha256(text.encode()).hexdigest(),
                    source_ink=ink.hex(),
                    normalized_source_sha256=norm.hex(),
                    words=len(forms),
                )
                selected.append((loc, text))
                counts["admitted"] += 1
                if len(selected) == limit:
                    break
                continue
        counts[reason] += 1
        rejected.append(
            dict(**address, reason=reason, **({"matches": matches} if matches else {}))
        )
    require(
        len(selected) == limit
        and sum(counts.values()) == selected[-1][0]["row"] - after,
        "Source roster incomplete",
    )
    return selected, dict(
        counts=counts,
        rejected=rejected,
        consumed_prefix=dict(
            through=after,
            normalized=len(norms[prefix]),
            eligible_renderable_ink=len(inks[prefix]),
        ),
    )


def bank_inputs(folder, locpath):
    for loc, (sid, words) in zip(
        prior.records(locpath), old.bank(folder, "dev", "sources"), strict=True
    ):
        key = sha256(b"".join(sha256(w).digest() for w in words)).hexdigest()
        require(
            sid == loc["id"]
            and len(words) == loc["words"]
            and key == loc["source_ink"],
            "Sealed source bank disagrees with locator",
        )
        yield loc, words


def inputs():
    """Yield (locator, tuple of native word bitmaps) using only source artifacts."""
    receipt = read(PUBLIC / "preparation.json")
    locpath = PUBLIC / LOC
    require(
        receipt["protocol_sha256"] == PROTOCOL_SHA
        and receipt["count"] == N
        and sha(locpath) == receipt["roster_sha256"]
        and sha(WORK / BANK) == receipt["bank_sha256"],
        "Source roster or bank seal differs",
    )
    yield from bank_inputs(WORK, locpath)


def write_bank(folder, rows):
    table = WordTable(old.render)
    pages = [(loc["id"], [table.encode(w) for w in text.split()]) for loc, text in rows]
    table.archive(folder / BANK, pages)


def run():
    started = monotonic()
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Registered protocol changed")
    WORK.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with (WORK / "prepare.lock").open("a") as lock, TemporaryDirectory(
        dir=WORK
    ) as stage:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (PUBLIC / "preparation.json").exists() and (WORK / BANK).exists():
            require(sum(1 for _ in inputs()) == N, "Incomplete installed bank")
            return
        stage = Path(stage)
        require(
            sha(old.DISCO / "manifest.json") == old.DISC_HASH,
            "Changed DiscoFuse manifest",
        )
        disco = read(old.DISCO / "manifest.json")
        require(sha(ZIP) == disco["archive_sha256"], "Changed local DiscoFuse archive")
        after = max(50_000, disco["splits"]["dev"]["raw_rows_scanned"])
        inks, norms, sizes = exclusions()
        with ZipFile(ZIP) as archive, archive.open(MEMBER) as stream:
            rows, audit = select(stream, after, N, inks, norms, old.text_ink)
        del inks, norms
        with packed(stage / LOC) as dest:
            for loc, _ in rows:
                dest.write(line(loc))
        write_bank(stage, rows)
        require(sum(1 for _ in bank_inputs(stage, stage / LOC)) == N, "Source replay")
        receipt = dict(
            count=N,
            protocol_sha256=PROTOCOL_SHA,
            archive_sha256=disco["archive_sha256"],
            member=MEMBER,
            selection=audit,
            prior_sources=sizes,
            operator_sha256=sha(Path(__file__)),
            first_row=rows[0][0]["row"],
            last_row=rows[-1][0]["row"],
            roster_sha256=sha(stage / LOC),
            bank_sha256=sha(stage / BANK),
            inputs="source fields 1 and 2 only",
            previous_opening_preparation_sha256=OPENING_SHA,
            previous_routing_freeze_sha256=ROUTING_SHA,
            previous_discofuse_manifest_sha256=old.DISC_HASH,
            release=disco["source"],
            license=disco["license"],
            license_url=disco["license_url"],
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            seconds=monotonic() - started,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )
        require(receipt["peak_rss_bytes"] < 4 << 30, "Preparation exceeded 4 GiB")
        for p in (LOC, BANK):
            final = (PUBLIC if p == LOC else WORK) / p
            if final.exists():
                require(
                    sha(final) == sha(stage / p), f"Refusing to replace different {p}"
                )
        seal = PUBLIC / "preparation.json"
        if seal.exists():
            previous = read(seal)
            require(
                all(
                    previous[key] == receipt[key]
                    for key in (
                        "protocol_sha256",
                        "count",
                        "roster_sha256",
                        "bank_sha256",
                    )
                ),
                "Reconstruction disagrees with published seal",
            )
        (stage / BANK).replace(WORK / BANK)
        (stage / LOC).replace(PUBLIC / LOC)
        if not seal.exists():
            save(stage / seal.name, receipt)
            (stage / seal.name).replace(seal)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run()
