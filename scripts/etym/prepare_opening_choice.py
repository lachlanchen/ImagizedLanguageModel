"""Build the next registered WikiSplit test cohort. Run with python -m scripts.etym.prepare_opening_choice.

inputs reads only source ink, source_texts reads only held source spellings, and
targets reads only the native answer bank. samples and originals follow the
clause-splice API. The authenticated training split is shared with that trial.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
import unicodedata
from zipfile import ZipFile, ZipInfo

from scripts.etym import prepare_clause_splice as old
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha
from scripts.etym.prepare_event_arguments import RAW, WordTable

ROOT = old.ROOT
PUBLIC = ROOT / "references/evidence/opening_choice/data"
DATA = ROOT / "artifacts/opening_choice/data"
PROTOCOL = ROOT / "references/visual_opening_choice_protocol.md"
LOC = "test.locators.jsonl.gz"
SPELLINGS = "test.source_text.jsonl.gz"
PNGS = "test.source_pngs.zip"
N = 256
STAGE_ZERO = ROOT / "artifacts/discofuse_optical_training"
PINS = {
    PROTOCOL: "03a77e8e861bd5a48dab7d8d41ff4b3d33e3869df8eddbd2aabe65f5aaa85264",
    Path(
        old.__file__
    ): "d3a91398454ad8a715a156b673bfbb652c8f3caee67b401a495a064a0220bd84",
    old.PUBLIC
    / "preparation.json": "e897bd0443c485ca7a3fa7558caa67045599281bc45f9bf6a84804749193e866",
    old.PUBLIC
    / "sources.json": "ad3630dab48db2dda0ddf242920ada7100ed0b949f2619f8dadcfd6bcf7ccc37",
    STAGE_ZERO
    / "freeze.json": "7c62bc71a48780c9e4102b59974a124215a66f064923cf11ab03952eff361e85",
}


def normalized(text):
    return sha256(
        " ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()
    ).digest()


def records(path):
    with gzip.open(path) as stream:
        yield from map(json.loads, stream)


def inputs(split):
    old.check_split(split)
    yield from old.bank(old.DATA if split == "train" else DATA, split, "sources")


def targets(split):
    old.check_split(split)
    yield from old.bank(old.DATA if split == "train" else DATA, split, "targets")


def samples(split):
    old.check_split(split)
    yield from old.native(old.DATA if split == "train" else DATA, split)


def originals(split):
    old.check_split(split)
    if split == "train":
        yield from old.originals(split)
    else:
        for loc, text, answers in old.released_rows(split, PUBLIC / LOC):
            yield loc["id"], text, answers


def source_texts(split):
    if split != "test":
        raise ValueError("Source-only spellings are prepared for test")
    for sid, text in records(DATA / SPELLINGS):
        yield sid, text


def checked_dependencies():
    from scripts.natural_reason_data import FONTS

    for p, h in PINS.items():
        require(sha(p) == h, f"Changed registered dependency {p}")
    prep = read(old.PUBLIC / "preparation.json")
    sources = read(old.PUBLIC / "sources.json")
    for name, h in prep["renderer_sha256"].items():
        require(sha(ROOT / name) == h, "Changed renderer " + name)
    require(sha(Path(FONTS[0])) == prep["primary_font_sha256"], "Changed glyph font")
    for name, h in prep["locators_sha256"].items():
        require(sha(old.PUBLIC / name) == h, "Changed previous locator " + name)
    for name, h in prep["banks_sha256"].items():
        require(sha(old.DATA / name) == h, "Changed previous bank " + name)
    for name, receipt in sources["files"].items():
        require(old.pin_release(name) == receipt, "Changed pinned release " + name)
    return prep, sources


def historical():
    """Match the prior ink indices and reconstruct normalized source words from pinned originals."""
    inks, band, provenance = old.prior_sources()
    require(
        provenance == read(old.PUBLIC / "sources.json")["historical_sources"],
        "Changed previous exposure sets",
    )
    norms = {}

    def add(name, texts):
        norms[name] = {normalized(t) for t in texts}

    # Authenticate the release text before deriving the stronger NFKC family key.
    with old.raw_stream("train") as stream:
        data = enumerate(stream, 1)

        def comparator():
            for rec in records(old.COMPARATOR):
                for i, row in data:
                    if i == rec["release_row"]:
                        break
                require(
                    i == rec["release_row"]
                    and sha256(row.rstrip(b"\r\n")).hexdigest() == rec["row_sha256"],
                    "Wrong boundary fit row",
                )
                yield row.split(b"\t", 1)[0].decode()

        add("boundary_comparator_100k", comparator())

    for name in ("tune.tsv", "validation.tsv"):
        with old.raw_path(name).open("rb") as stream:
            add("wikisplit_" + name, (v.split(b"\t", 1)[0].decode() for v in stream))
    for path in old.PRIOR_PINS:
        name = str(path.relative_to(ROOT))
        if path.name == "asset.valid.orig":
            add(name, path.read_text().splitlines())
        elif path.name == "en_wikisplit.jsonl.gz":
            add(name, (r["source"] for r in records(path)))
        elif path.name in ("inputs.json", "training_pairs.json", "pages.json"):
            add(name, (r["source"] for r in read(path)))
        elif path.name.endswith("locators.jsonl.gz"):
            with ExitStack() as stack:
                handles = {}
                norms[name] = set()
                for loc in records(path):
                    f = loc["file"]
                    if f not in handles:
                        handles[f] = stack.enter_context((RAW / f).open("rb"))
                    stream = handles[f]
                    stream.seek(loc["offset"])
                    raw = stream.read(loc["length"])
                    require(sha256(raw).hexdigest() == loc["sha256"], "Changed UD row")
                    forms = [
                        v[1]
                        for row in raw.decode().splitlines()
                        if (v := row.split("\t"))[0].isdigit()
                    ]
                    norms[name].add(normalized(" ".join(forms)))

    disco = read(old.DISCO / "manifest.json")
    inks["development_band"] = {band}
    norms["development_band"] = set()
    for split in ("train", "dev"):
        name = "discofuse_" + split + "_originals_and_twins"
        file = old.DISCO / (split + ".locators.jsonl.gz")
        require(
            sha(file) == disco["files"][file.name],
            "Changed DiscoFuse normalized roster",
        )
        norms[name] = set()
        for r in records(file):
            norms[name].update((bytes.fromhex(r[5]), bytes.fromhex(r[6])))
            if r[0] == old.BAND:
                norms["development_band"].add(bytes.fromhex(r[5]))
    require(len(norms["development_band"]) == 1, "Missing band source address")

    roster = STAGE_ZERO / "roster.tsv.gz"
    require(
        sha(roster) == read(STAGE_ZERO / "freeze.json")["private_files"][roster.name],
        "Changed DiscoFuse optical roster",
    )
    name = "discofuse_100k_optical_census"
    inks[name], norms[name] = set(), set()
    with gzip.open(roster) as stream:
        next(stream)
        for n, raw in enumerate(stream, 1):
            text = raw.split(b"\t", 1)[0].decode()
            norms[name].add(normalized(text))
            try:
                inks[name].add(old.text_ink(text))
            except old.Unrenderable:
                pass
        require(n == 100000, "Incomplete DiscoFuse optical roster")

    for split in ("train", "test"):
        name = "prior_clause_splice_" + split
        inks[name], norms[name] = set(), set()
        for loc, text, _ in old.released_rows(
            split, old.PUBLIC / (split + ".locators.jsonl.gz")
        ):
            inks[name].add(bytes.fromhex(loc["source_ink"]))
            norms[name].add(normalized(text))
    require(inks.keys() == norms.keys(), "Incomplete normalized exclusion sets")
    return inks, norms


def candidates(after, limit, inks, norms):
    """Walk past the consumed prefix. Apply only structural/renderability filters to target strings."""
    seen_ink, seen_norm = set(), set()
    rows = []
    counts = Counter()
    hits = {name: Counter(ink=0, normalized=0) for name in inks}
    excluded = []
    with old.raw_stream("test") as stream:
        for i, raw in enumerate(stream, 1):
            if i <= after:
                continue
            counts["examined"] += 1
            parsed = old.parse(raw)
            if parsed is None:
                reason = "malformed"
            else:
                text, answers = parsed
                if len(answers) != 2:
                    reason = "target_count"
                elif not 4 <= len(text.split()) <= 80:
                    reason = "source_length"
                elif not all(1 <= len(t.split()) <= 100 for t in answers):
                    reason = "target_length"
                else:
                    reason = None
                    try:
                        ink = old.text_ink(text)
                        target_keys = [old.text_ink(t).hex() for t in answers]
                    except old.Unrenderable:
                        reason = "unrenderable"
            if reason is None:
                key = normalized(text)
                matches = {}
                for name in inks:
                    fields = [
                        k
                        for k, yes in (
                            ("ink", ink in inks[name]),
                            ("normalized", key in norms[name]),
                        )
                        if yes
                    ]
                    if fields:
                        hits[name].update(fields)
                        matches[name] = fields
                if matches:
                    reason = "prior_overlap"
                elif key in seen_norm or ink in seen_ink:
                    reason = "within_cohort_duplicate"
                else:
                    seen_norm.add(key)
                    seen_ink.add(ink)
                    rows.append(
                        dict(
                            id=f"wikisplit/test/{i}",
                            row=i,
                            offset=stream.tell() - len(raw),
                            length=len(raw),
                            row_sha256=sha256(raw).hexdigest(),
                            source_ink=ink.hex(),
                            normalized_source_sha256=key.hex(),
                            source_text_sha256=sha256(text.encode()).hexdigest(),
                            target_inks=target_keys,
                        )
                    )
                    counts["admitted"] += 1
                    if len(rows) == limit:
                        break
                    continue
            counts[reason] += 1
            excluded.append(
                dict(
                    row=i,
                    reason=reason,
                    **({"matches": matches} if reason == "prior_overlap" else {}),
                )
            )
    require(
        len(rows) == limit and counts["examined"] == len(rows) + len(excluded),
        "Incomplete release-order selection",
    )
    return rows, dict(
        counts=counts,
        excluded=excluded,
        overlaps=hits,
        distinct_prior={
            name: dict(ink=len(inks[name]), normalized=len(norms[name]))
            for name in inks
        },
    )


def png(words):
    from ilm.visual_lm.natural_reason import picture

    out = BytesIO()
    picture(words).save(out, format="PNG", compress_level=3)
    return out.getvalue()


def prepare_native(stage, locpath):
    """Freeze all source pages and spellings before writing the separate native answer bank."""
    src = WordTable(old.render)
    source_rows = []
    pngs = {}
    with packed(stage / SPELLINGS) as spellings, ZipFile(stage / PNGS, "w") as archive:
        for loc, text, _ in old.released_rows("test", locpath):
            forms = text.split()
            sid = loc["id"]
            blob = png(tuple(map(old.render, forms)))
            digest = sha256(blob).hexdigest()
            pngs[sid] = digest
            archive.writestr(ZipInfo(digest + ".png"), blob)
            source_rows.append([sid, [src.encode(w) for w in forms]])
            spellings.write(line([sid, text]))
    src.archive(stage / "test.sources.zip", source_rows)
    answers = WordTable(old.render)
    target_rows = []
    for loc, _, pair in old.released_rows("test", locpath):
        target_rows.append(
            [loc["id"], [[answers.encode(w) for w in t.split()] for t in pair]]
        )
    answers.archive(stage / "test.targets.zip", target_rows)
    return pngs


def verify_native(folder, locpath):
    from PIL import Image
    from ilm.visual_lm.natural_reason import read_runs

    with ZipFile(folder / PNGS) as archive:
        count = 0
        for (sid, source, answers), (loc, text, refs), (tid, spelling) in zip(
            old.native(folder, "test"),
            old.released_rows("test", locpath),
            records(folder / SPELLINGS),
            strict=True,
        ):
            blob = archive.read(loc["source_png_sha256"] + ".png")
            require(
                sid == loc["id"] == tid
                and text == spelling
                and normalized(text).hex() == loc["normalized_source_sha256"]
                and sha256(text.encode()).hexdigest() == loc["source_text_sha256"]
                and sha256(blob).hexdigest() == loc["source_png_sha256"],
                "Source metadata differs",
            )
            with Image.open(BytesIO(blob)) as image:
                require(
                    tuple(w for row in read_runs(image) for w in row) == source,
                    "PNG segmentation differs",
                )
            require(
                blob == png(source)
                and source == tuple(map(old.render, text.split()))
                and old.text_ink(text).hex() == loc["source_ink"],
                "Release source differs from native bytes",
            )
            require(
                answers == tuple(tuple(map(old.render, t.split())) for t in refs)
                and [old.text_ink(t).hex() for t in refs] == loc["target_inks"],
                "Native answers differ from release",
            )
            count += 1
        require(count == len(archive.namelist()) == N, "Wrong held source count")


def write_locs(path, rows):
    with packed(path) as out:
        for row in rows:
            out.write(line(row))


def run(mode):
    start = monotonic()
    prep, sources = checked_dependencies()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    receipt = PUBLIC / "preparation.json"
    previous = read(receipt) if receipt.exists() else None
    with (DATA / "preparation.lock").open("a") as lock, TemporaryDirectory(
        dir=DATA
    ) as td:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(td)
        locpath = PUBLIC / LOC
        if mode == "build":
            last = max(r["row"] for r in records(old.PUBLIC / LOC))
            inks, norms = historical()
            rows, selection = candidates(last, N, inks, norms)
            locpath = stage / LOC
            write_locs(locpath, rows)
        else:
            require(
                previous and sha(locpath) == previous["locators_sha256"],
                "Missing or changed fresh locator seal",
            )
        if mode != "verify":
            pngs = prepare_native(stage, locpath)
            if mode == "build":
                for r in rows:
                    r["source_png_sha256"] = pngs[r["id"]]
                write_locs(locpath, rows)
        folder = DATA if mode == "verify" else stage
        verify_native(folder, locpath)
        files = {
            n: sha(folder / n)
            for n in ("test.sources.zip", PNGS, SPELLINGS, "test.targets.zip")
        }
        if previous:
            require(
                files == previous["files_sha256"]
                and sha(locpath) == previous["locators_sha256"],
                "Restored files differ from frozen cohort",
            )
        if mode == "build":
            doc = dict(
                protocol_commit="9c1dc3397db075c2addbd1bcf7c9b346a426b08d",
                protocol_sha256=PINS[PROTOCOL],
                operator_sha256=sha(Path(__file__)),
                wiki_revision=old.REV,
                attribution=sources["attribution"],
                license_url=sources["license_url"],
                release_url=sources["tree"],
                release_files=sources["files"],
                dependency_sha256={
                    str(p.relative_to(ROOT)): h for p, h in PINS.items()
                },
                renderer_sha256=prep["renderer_sha256"],
                primary_font_sha256=prep["primary_font_sha256"],
                prior_data_files_sha256=prep["banks_sha256"],
                prior_locators_sha256=prep["locators_sha256"],
                locators_sha256=sha(locpath),
                files_sha256=files,
                prior_test_prefix_skipped=last,
                first_held_row=rows[0]["row"],
                last_held_row=rows[-1]["row"],
                selection=selection,
                audit=dict(
                    raw_rows=N,
                    source_png_roundtrips=N,
                    source_spellings=N,
                    native_target_sentences=2 * N,
                ),
                indexing="One-based official release row. Offset and length use original uncompressed bytes with line ending. Ink hashes bind ordered SHA-256 word-image digests. Source text hash binds original UTF-8. Normalized hash uses NFKC, casefold and split/join whitespace.",
                exposure="Official test rows through the previous cohort endpoint are development. Both spellings and native word sequences were checked against the enumerated populations. WikiSplit derives from public Wikipedia. Paraphrases, retokenized variants, shared article origins and unrecorded exposures can remain.",
                rebuild="python -m scripts.etym.prepare_opening_choice --restore rebuilds native files from pinned release and locators. --verify checks each bank, PNG and corresponding original row.",
                resources=dict(
                    cpu=1,
                    gpu=False,
                    seconds=monotonic() - start,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * 1024,
                ),
            )
            if previous:
                require(
                    selection == previous["selection"], "Release-order recount changed"
                )
            else:
                save(stage / receipt.name, doc)
        if mode != "verify":
            for n in files:
                (stage / n).replace(DATA / n)
        if mode == "build" and not previous:
            locpath.replace(PUBLIC / LOC)
            (stage / receipt.name).replace(receipt)
    print(
        f"{mode}: {N} held sources and {2*N} native target sentences verified",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    resource.setrlimit(resource.RLIMIT_CPU, (900, 905))
    run("restore" if args.restore else "verify" if args.verify else "build")
