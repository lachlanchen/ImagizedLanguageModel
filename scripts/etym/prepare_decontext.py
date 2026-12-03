"""Restore and verify the human Decontextualization release. Run as a module."""

from collections import Counter, defaultdict
from hashlib import sha1, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile
import fcntl
import gzip
import itertools
import json
import os
import re
import unicodedata

from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/decontext/data"
RAW = WORK / "raw"
PUBLIC = ROOT / "references/evidence/decontext_data"
PROTOCOL = ROOT / "references/decontext_source_qualification_protocol.md"
DISCO = ROOT / "artifacts/discofuse_paired_writer/data"
SPLITS = ("train", "dev", "held")
RAW_REV = "e34ee16467f3ff6f9fc90a8f6ba9b7b35bc4cf29"
PQ_REV = "c4dae06cfd01ec174f60147c2466592861b468fd"
SPECS = {
    "train": (
        "train",
        11290,
        "01710796f492d2fafc266d0a12bf5085882a5030",
        "train-00000-of-00001-b0363eb7585ede2a",
        "b6b8c2115dc73bcb7aeb8d01cca3dd6c530c56bddca6e3ff459779fa99672ab4",
    ),
    "dev": (
        "dev",
        1945,
        "f26fb646671311e8617f1324b94a5f0959262886",
        "validation-00000-of-00001-52ff42debf0f3084",
        "01fc0990cca7bb2287384445d54b800ff7bb9f178fbfdf6611659fb46a6645a0",
    ),
    "held": (
        "test",
        1945,
        "37ac980184bd561c0b11742373366d556f390907",
        "test-00000-of-00001-3708b297c044a283",
        "e6ad0e6b719eada4f679cab7f627a7ada82805aae74459ab608b48d443c1a1d7",
    ),
}


def h(s):
    return sha256(s.encode()).hexdigest()


def acquire():
    RAW.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for part, (release, n, blob, stem, oid) in SPECS.items():
        for ext, url, pin in [
            (
                "jsonl",
                f"https://raw.githubusercontent.com/Tswings/ECSP/{RAW_REV}/decontext_dataset/decontext_{release}.jsonl",
                blob,
            ),
            (
                "parquet",
                f"https://huggingface.co/datasets/nfliu/decontextualization/resolve/{PQ_REV}/data/{stem}.parquet",
                oid,
            ),
        ]:
            dest = RAW / f"{part}.{ext}"

            def identity(path):
                if ext == "parquet":
                    return sha(path)
                digest = sha1(f"blob {path.stat().st_size}\0".encode())
                with path.open("rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        digest.update(block)
                return digest.hexdigest()

            if not dest.exists():
                with TemporaryDirectory(dir=RAW) as td:
                    temp = Path(td) / dest.name
                    with urlopen(url, timeout=45) as src, temp.open("wb") as out:
                        for block in iter(lambda: src.read(1 << 20), b""):
                            out.write(block)
                    require(
                        identity(temp) == pin, "Downloaded object identity mismatch"
                    )
                    temp.replace(dest)
            require(identity(dest) == pin, "Cached object identity mismatch")
            receipt[dest.name] = dict(
                url=url,
                upstream_identity=pin,
                bytes=dest.stat().st_size,
                sha256=sha(dest),
            )
    return receipt


def normalized(text):
    return " ".join(
        re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold())
    )


def title_key(text):
    return normalized(text.replace("_", " "))


def article_keys(row):
    from urllib.parse import parse_qs

    u = urlsplit(row["article_url"])
    title = (
        parse_qs(u.query).get("title") or [unquote(u.path.removeprefix("/wiki/"))]
    )[0]
    return {title_key(v) for v in (row["page_title"], title) if v}


def source_span(paragraph, sentence, start, end):
    buf = paragraph.encode()
    if start >= 0 and end >= start and sentence:
        for name, stop in (("byte_exclusive", end), ("byte_inclusive", end + 1)):
            if stop <= len(buf) and buf[start:stop] == sentence.encode():
                a = len(buf[:start].decode())
                return (a, a + len(sentence)), name
        for name, stop in (("char_exclusive", end), ("char_inclusive", end + 1)):
            if stop <= len(paragraph) and paragraph[start:stop] == sentence:
                return (start, stop), name
        a = paragraph.find(sentence)
        if a >= 0 and paragraph.find(sentence, a + 1) < 0:
            return (a, a + len(sentence)), "unique_exact"
        pattern = r"\s+".join(map(re.escape, sentence.split()))
        matches = list(re.finditer(pattern, paragraph)) if pattern else []
        if len(matches) == 1:
            return matches[0].span(), "unique_whitespace"
    return None, "unresolved"


def checked_rows(split):
    import pyarrow.parquet as pq

    meta = SPECS[split]
    mirror = (
        r
        for batch in pq.ParquetFile(RAW / f"{split}.parquet").iter_batches(
            batch_size=128, use_threads=False
        )
        for r in batch.to_pylist()
    )
    with (RAW / f"{split}.jsonl").open("rb") as raw:
        for n, (binary, copy) in enumerate(itertools.zip_longest(raw, mirror), 1):
            require(
                binary is not None and copy is not None,
                f"Split length mismatch {split} row {n}",
            )
            r = json.loads(binary)
            require(
                r.keys() == copy.keys()
                and all(r[k] == copy[k] for k in r if k != "annotations"),
                f"Source mismatch {split} row {n}",
            )
            extra = Counter()
            for j, (a, b) in enumerate(
                itertools.zip_longest(r["annotations"], copy["annotations"])
            ):
                require(
                    a is not None
                    and b is not None
                    and b.keys() <= a.keys()
                    and all(a[k] == v for k, v in b.items()),
                    f"Vote mismatch {split} row {n}, annotation {j}",
                )
                require(
                    a.keys() - b.keys() <= {"changes"}
                    and {
                        "category",
                        "worker_id",
                        "example_id",
                        "original_sentence",
                        "decontextualized_sentence",
                    }
                    <= b.keys(),
                    f"Unexpected annotation projection {split} row {n}",
                )
                extra.update(a.keys() - b.keys())
            origin = dict(
                split=meta[0],
                row=n,
                example_id=r["example_id"],
                offset=raw.tell() - len(binary),
                length=len(binary),
                row_sha256=sha256(binary).hexdigest(),
            )
            yield r, origin, extra
        require(n == meta[1], f"Official denominator mismatch {split}")


def protected_wikipedia(texts):
    """Keep query-sized indices. Read source columns without decoding the target or type."""
    import collections
    from scripts.etym import prepare_clause_splice as wiki
    from scripts.etym.audit_discourse_coverage import ZIP

    lookup = defaultdict(set)
    for component, values in texts:
        for s in values:
            lookup[normalized(s)].add(component)
    spacekeys = defaultdict(set)
    for component, values in texts:
        for s in values:
            sp = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
            spacekeys[h(sp)].add(component)
    matched = defaultdict(set)
    scans = collections.Counter()
    pins = {}

    # Normalization cannot create a match for ASCII words missing from every query.
    def test(name, source):
        scans[name] += 1
        key = normalized(source)
        matched[name].update(lookup.get(key, ()))

    manifest = read(wiki.PUBLIC / "sources.json")["files"]
    for member in ("train.tsv.zip", "tune.tsv", "validation.tsv", "test.tsv"):
        path = wiki.raw_path(member)
        pin = sha(path)
        require(pin == manifest[member]["sha256"], "WikiSplit source binding")
        pins[str(path.relative_to(ROOT))] = pin
        if member == "train.tsv.zip":
            with ZipFile(path) as archive, archive.open("train.tsv") as f:
                for raw in f:
                    test("wikisplit_train", raw[: raw.index(b"\t")].decode())
        else:
            with path.open("rb") as f:
                for raw in itertools.islice(f, 513 if member == "test.tsv" else None):
                    test("wikisplit_" + member, raw[: raw.index(b"\t")].decode())
    disc = read(DISCO / "manifest.json")
    require(
        sha(DISCO / "manifest.json") == wiki.DISC_HASH
        and sha(ZIP) == disc["archive_sha256"],
        "DiscoFuse release binding",
    )
    pins[str(ZIP.relative_to(ROOT))] = disc["archive_sha256"]
    with ZipFile(ZIP) as z:
        for name, limit in (("train", 1971388), ("dev", 50769)):
            with z.open(disc["splits"][name]["member"]) as f:
                next(f)
                for raw in itertools.islice(f, limit):
                    p = raw.index(b"\t")
                    q = raw.index(b"\t", p + 1)
                    for s in (raw[:p], raw[p + 1 : q]):
                        if s.strip():
                            test("discofuse_" + name, s.decode())
            path = DISCO / (name + ".locators.jsonl.gz")
            pin = sha(path)
            require(pin == disc["files"][path.name], "DiscoFuse family binding")
            pins[str(path.relative_to(ROOT))] = pin
            with gzip.open(path) as f:
                for a in map(json.loads, f):
                    for key in a[5:7]:
                        scans[
                            "discofuse_" + name + "_normalized_original_and_twin"
                        ] += 1
                        matched[
                            "discofuse_" + name + "_normalized_original_and_twin"
                        ].update(spacekeys.get(key, ()))
    return matched, dict(
        source_identities_examined=scans,
        component_hits={k: len(v) for k, v in matched.items()},
        input_sha256=pins,
    )


def target_strings(annotations):
    out = []
    for a in annotations:
        cat = a["category"]
        require(
            cat in ("DONE", "UNNECESSARY", "IMPOSSIBLE"), f"Unregistered label {cat}"
        )
        v = (
            a["decontextualized_sentence"]
            if cat == "DONE"
            else a["original_sentence"]
            if cat == "UNNECESSARY"
            else ""
        )
        require(
            isinstance(v, str) and (cat == "IMPOSSIBLE" or v.strip()),
            "Missing human answer",
        )
        if v and v not in out:
            out.append(v)
    return out


def build(stage, blobs):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = []
    unfiltered = {}
    stats = {}
    for split in SPLITS:
        status, categories, extras, offsets, multiplicity = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        ids = set()
        for r, origin, extra in checked_rows(split):
            sid = f"decontext/{split}/{r['example_id']}"
            require(sid not in ids, "Duplicate upstream example ID in split")
            ids.add(sid)
            s = r["original_sentence"]
            require(
                all(a["original_sentence"] == s for a in r["annotations"]),
                "Disagreeing source sentences",
            )
            span, mode = source_span(
                r["paragraph_text"],
                s,
                r["sentence_start_byte_offset"],
                r["sentence_end_byte_offset"],
            )
            offsets[mode] += 1
            title = article_keys(r)
            require(title, "Empty article identity")
            keys = sorted(
                ["article/" + x for x in title]
                + ["text/" + h(normalized(x)) for x in (s, r["paragraph_text"])]
            )
            base = root(keys[0])
            for k in keys[1:]:
                other = root(k)
                base, other = sorted((base, other))
                parent[other] = base
            src = dict(
                id=sid,
                article_url=r["article_url"],
                title=r["page_title"],
                sections=r["section_title"],
                paragraph=r["paragraph_text"],
                sentence=s,
                span=span,
            )
            votes = r["annotations"]
            categories.update(a["category"] for a in votes)
            extras.update(extra)
            multiplicity[len(votes)] += 1
            origin.update(
                offset_mode=mode,
                upstream_start=r["sentence_start_byte_offset"],
                upstream_end=r["sentence_end_byte_offset"],
            )
            rows.append(
                dict(
                    part=split,
                    source=src,
                    votes=votes,
                    origin=origin,
                    key=keys[0],
                    article_aliases=title,
                )
            )
        unfiltered[split] = dict(
            rows=len(ids),
            categories=categories,
            votes_per_input=multiplicity,
            additional_raw_fields=extras,
            offset_modes=offsets,
        )
    parts = defaultdict(set)
    for r in rows:
        r["component"] = root(r["key"])
        parts[r["component"]].add(r["part"])
    queries = [
        (r["component"], (r["source"]["sentence"], r["source"]["paragraph"]))
        for r in rows
    ]
    previous, prior_receipt = protected_wikipedia(queries)
    blocked = set().union(*previous.values())
    demo = {
        r["component"]
        for r in rows
        if r["article_aliases"]
        & {"venus", "venus ( planet )", "croatia national football team"}
    }
    excluded = []
    admitted = {s: {} for s in SPLITS}
    published = {s: [] for s in SPLITS}
    for r in rows:
        s, split, g = r["source"], r["part"], r["component"]
        causes = [
            label
            for match, label in (
                (g in demo, "public_example"),
                (g in blocked, "previous_wikipedia_source"),
                (
                    SPLITS.index(split) < max(SPLITS.index(v) for v in parts[g]),
                    "higher_priority_official_split",
                ),
                (s["span"] is None, "unresolved_source_span"),
            )
            if match
        ]
        if causes:
            excluded.append(
                dict(id=s["id"], component=h(g), raw=r["origin"], causes=causes)
            )
            continue
        key = (
            s["title"],
            tuple(s["sections"]),
            s["paragraph"],
            tuple(s["span"]),
            s["sentence"],
        )
        item = admitted[split].setdefault(
            key, dict(source=s, component=h(g), raw=[], annotations=[])
        )
        item["raw"].append(r["origin"])
        item["annotations"].extend(r["votes"])
    write_lines(stage / "excluded.jsonl.gz", excluded)
    audits = defaultdict(list)
    files = {}
    for split in SPLITS:
        sources = []
        refs = []
        manifest = []
        counts = Counter()
        vote_counts = Counter()
        offsets = Counter()
        for item in admitted[split].values():
            s = item["source"]
            sid = s["id"]
            votes = item["annotations"]
            targets = target_strings(votes)
            cats = {a["category"] for a in votes}
            counts.update(["inputs"])
            counts["original_rows"] += len(item["raw"])
            counts["multiple_distinct_targets"] += len(targets) > 1
            counts["conflicting_categories"] += len(cats) > 1
            counts["no_writable_target"] += not targets
            counts["identity_available"] += s["sentence"] in targets
            counts["changed_available"] += any(t != s["sentence"] for t in targets)
            counts["any_unnecessary"] += "UNNECESSARY" in cats
            counts["any_impossible"] += "IMPOSSIBLE" in cats
            vote_counts.update(a["category"] for a in votes)
            offsets.update(a["offset_mode"] for a in item["raw"])
            if split == "train":
                ink = set(
                    " ".join([s["title"], *s["sections"], s["paragraph"]]).split()
                )
                for i, a in enumerate(votes):
                    cat = a["category"]
                    t = a["decontextualized_sentence"]
                    if cat == "DONE":
                        counts["done_literal_changed"] += t != s["sentence"]
                        counts["done_literal_identity"] += t == s["sentence"]
                        counts["done_all_words_in_context"] += all(
                            w in ink for w in t.split()
                        )
                    if (cat != "DONE" or t != s["sentence"]) and not any(
                        x["category"] == cat
                        and (
                            cat != "DONE"
                            or x["decontextualized_sentence"] != s["sentence"]
                        )
                        for x in votes[:i]
                    ):
                        audits[cat].append(
                            (h("decontext-training-read-1|" + sid), sid, i)
                        )
            sources.append(s)
            refs.append(dict(id=sid, annotations=votes, targets=targets))
            manifest.append(
                dict(
                    id=sid,
                    component=item["component"],
                    article_sha256=h(title_key(s["title"])),
                    paragraph_sha256=h(s["paragraph"]),
                    sentence_sha256=h(s["sentence"]),
                    span=s["span"],
                    raw=item["raw"],
                )
            )
        for name, values in (
            ("sources", sources),
            ("references", refs),
            ("manifest", manifest),
        ):
            path = stage / f"{split}.{name}.jsonl.gz"
            write_lines(path, values)
            files[path.name] = sha(path)
        published[split] = manifest
        stats[split] = dict(
            counts=counts,
            annotation_categories=vote_counts,
            offset_modes=offsets,
            unique_article_titles=len({v["article_sha256"] for v in manifest}),
            components=len({v["component"] for v in manifest}),
        )
    for a, b in itertools.combinations(SPLITS, 2):
        for key in (
            "component",
            "paragraph_sha256",
            "sentence_sha256",
            "article_sha256",
        ):
            require(
                {v[key] for v in published[a]}.isdisjoint(v[key] for v in published[b]),
                f"Overlap {a}/{b} {key}",
            )
    audit = [
        dict(category=cat, id=sid, annotation_index=i)
        for cat, n in (("DONE", 24), ("UNNECESSARY", 8), ("IMPOSSIBLE", 8))
        for _, sid, i in sorted(audits[cat])[:n]
    ]
    save(stage / "audit_roster.json", audit)
    files["audit_roster.json"] = sha(stage / "audit_roster.json")
    files["excluded.jsonl.gz"] = sha(stage / "excluded.jsonl.gz")
    receipt = dict(
        official=unfiltered,
        admitted=stats,
        excluded_rows=len(excluded),
        excluded_reasons=Counter(c for r in excluded for c in r["causes"]),
        raw_objects=blobs,
        protected_screen=prior_receipt,
        files_sha256=files,
        registration_sha256=sha(PROTOCOL),
        builder_sha256=sha(Path(__file__)),
        source="Choi et al., TACL 2021. English Wikipedia. Human Decontextualization release reproduced from matching mirrors.",
        license="Creative Commons Share-Alike 3.0 (authors' dataset README); attribute Wikipedia, Choi et al. and the archive providers.",
        cross_split_collisions_after_admission=0,
    )
    save(stage / "preparation.json", receipt)


def write_lines(path, values):
    with packed(path) as f:
        for value in values:
            f.write(line(value))


def store(split, kind):
    require(
        split in SPLITS and kind in ("sources", "references"), "Unknown split or bank"
    )
    path = WORK / f"{split}.{kind}.jsonl.gz"
    prep = read(PUBLIC / "preparation.json")
    require(sha(path) == prep["files_sha256"][path.name], "Changed bank")
    with gzip.open(path) as f:
        yield from map(json.loads, f)


def inputs(split):
    yield from store(split, "sources")


def references(split):
    yield from store(split, "references")


def samples(split="train"):
    require(
        split == "train",
        "Use inputs(split) for evaluation; references(split) after output freeze",
    )
    for s, a in zip(inputs(split), references(split), strict=True):
        require(s["id"] == a["id"], "Mismatched source/reference ID")
        yield s | a


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    with (WORK / "prepare.lock").open("a") as lock, TemporaryDirectory(dir=WORK) as td:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(td)
        build(stage, acquire())
        for p in stage.iterdir():
            final = (
                WORK if ".sources." in p.name or ".references." in p.name else PUBLIC
            ) / p.name
            if final.exists():
                require(sha(p) == sha(final), "Existing output differs " + final.name)
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            final = (
                WORK if ".sources." in p.name or ".references." in p.name else PUBLIC
            ) / p.name
            p.replace(final)


if __name__ == "__main__":
    main()
