"""Build the registered DiscoFuse visual pairs. Run python -m scripts.etym.prepare_discourse_twins."""

import array
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import fcntl
import ast
import os
import re
import resource
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"

from scripts.etym import audit_discourse_coverage as zero  # noqa: E402
from ilm.visual_lm.discourse_actions import Edits  # noqa: E402
import numpy as np  # noqa: E402

WORK = ROOT / "artifacts/discofuse_paired_writer"
DATA = WORK / "data"
PUBLIC = ROOT / "references/evidence/discofuse_paired_writer/manifest.json"
PROTO = ROOT / "references/discofuse_paired_writer_protocol.md"
PROTO_HASH = "29a24c8486a5ed6c67f2e19f0516c96f635fcddde9081b86e19eb0ecd72a8c0b"
STAGE_ZERO_HASH = "df6bcb796920f7bb332cac59d77a921df1d678121837e725ae41890e3549a98a"
TARGET = {"train": 1_000_000, "dev": 1_024}
MARK = re.compile(r"(?<!\w)(possibly|probably|perhaps|may|might|said\s+to)(?!\w)", re.I)


def normalized(tokens):
    text = unicodedata.normalize("NFKC", " ".join(tokens)).casefold()
    return sha256(" ".join(text.split()).encode()).digest()


def pixel_key(ids):
    return sha256(array.array("I", ids).tobytes()).digest()


def occurrences(tokens):
    """Return marker, covered token interval and whether the marker spans whole words."""
    text = " ".join(tokens)
    found = list(MARK.finditer(text))
    if not found:
        return []
    spans = []
    start = 0
    for w in tokens:
        spans.append((start, start + len(w)))
        start += len(w) + 1
    out = []
    for m in found:
        idx = [i for i, (a, b) in enumerate(spans) if a < m.end() and b > m.start()]
        if not idx:
            raise ValueError("Marker outside tokens")
        i, j = idx[0], idx[-1] + 1
        out.append(
            (m.group().casefold(), i, j, (spans[i][0], spans[j - 1][1]) == m.span())
        )
    return out


class Catalog:
    def __init__(self):
        from scripts.natural_reason_data import glyph

        self.surface = zero.Surface(glyph)
        self.words = []
        self.index = {}
        with ZipFile(zero.BANK) as z:
            names = sorted(z.namelist())
            zero.require(
                names == [f"{i:06d}.ink" for i in range(1, 3429)],
                "Atlas member mismatch",
            )
            self.bank = []
            for name in names:
                raw = z.read(name)
                seq = tuple(
                    self.surface.atom(raw[i : i + 1024])
                    for i in range(0, len(raw), 1024)
                )
                self.bank.append(self.word_id(seq))
        self.bank_glyphs = frozenset(range(len(self.surface.raw)))
        zero.require(
            len(self.bank_glyphs) == 172 and len(self.words) == 3428,
            "Atlas shape mismatch",
        )
        # Populate the finite marks and ASCII source case letters before the first
        # row. Later discovered images cannot expand this frozen grammar.
        for i in range(0x110000):
            c = chr(i)
            if unicodedata.category(c).startswith("P") or c.isascii() and c.isalpha():
                self.surface.char(c)
        self.edits = Edits.from_ids(glyph, self.surface.ids, self.bank_glyphs)
        self.variants = lru_cache(maxsize=32768)(self.edits.variants)
        self.bank_exact = set(self.words)
        self.bank_eligible = {v for w in self.words for v in self.variants(w)}

    def word_id(self, w):
        i = self.index.get(w)
        if i is None:
            i = len(self.words)
            self.words.append(w)
            self.index[w] = i
        return i

    def reachable(self, source, target):
        missing = target.difference(source, self.bank_exact)
        if not missing:
            return "copy"
        missing.difference_update(self.bank_eligible)
        if missing:
            for w in source:
                missing.difference_update(self.variants(w))
                if not missing:
                    break
        return None if missing else "edit"

    def export(self, folder):
        from ilm.visual_lm.natural_reason import shape
        from scripts.natural_reason_data import glyph

        final = Edits.from_ids(glyph, self.surface.ids, self.bank_glyphs)
        zero.require(
            final.as_dict() == self.edits.as_dict(), "Optical edit table drift"
        )
        zero.save(folder / "edits.json", final.as_dict())
        np.save(
            folder / "glyphs.npy",
            np.frombuffer(b"".join(self.surface.raw), np.uint8).reshape(-1, 32, 32),
        )
        np.save(folder / "bank_ids.npy", np.asarray(self.bank, dtype=np.int64))
        f = np.lib.format.open_memmap(
            folder / "features.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(self.words), 200),
        )
        with (folder / "words.jsonl").open("wb") as stream:
            for i, w in enumerate(self.words):
                stream.write(zero.line(w))
                f[i] = shape(b"".join(self.surface.raw[g] for g in w))
        f.flush()
        del f
        shape.cache_clear()


def exchange_plan(source, groups, blocked):
    own = set(source)
    excl = [set(groups[0]) - set(groups[1]), set(groups[1]) - set(groups[0])]
    chosen = []
    for group, allowed in zip(groups, excl, strict=True):
        pick = next(
            (
                w
                for w in group
                if len(w) >= 4 and w in own and w in allowed and w not in blocked
            ),
            None,
        )
        if pick is None:
            return None
        chosen.append(pick)
    return chosen


def hedge_plans(markers, groups):
    src, *targets = markers
    counts = Counter(a for a, *_ in src)
    for marker, lo, hi, whole in src:
        if not whole or counts[marker] != 1:
            continue
        for g, marks in enumerate(targets):
            for key, i, j, full in marks:
                if key == marker and full and len(groups[g]) > j - i:
                    yield marker, lo, hi, g, i, j


def mark_counts(groups):
    return Counter(
        m.group().casefold() for words in groups for m in MARK.finditer(" ".join(words))
    )


def twins(source, groups, parts, markers, prefer, catalog):
    text = parts[0]
    targets = set(groups[0]) | set(groups[1])
    orig = set(source)
    own = catalog.reachable(orig, targets)
    if not own:
        return None, "original_unreachable"
    blocked = {
        w
        for ws, ms in zip([source, *groups], markers, strict=True)
        for _, i, j, _ in ms
        for w in ws[i:j]
    }
    for kind in (prefer, "exchange" if prefer == "hedge" else "hedge"):
        if kind == "exchange":
            chosen = exchange_plan(source, groups, blocked)
            if chosen is None:
                continue
            a, b = chosen
            swap = {a: b, b: a}
            ts = [swap.get(w, w) for w in source]
            tg = [[swap.get(w, w) for w in group] for group in groups]
            labels = {a: text[source.index(a)], b: text[source.index(b)]}
            ts_text = [
                labels[swap[w]] if w in swap else t
                for w, t in zip(source, text, strict=True)
            ]
            # Exchanging "said" can create a marker across a new word boundary.
            # Check for optical aliases as well whenever the page contains a marker.
            if any(markers) or any(
                "said" in label.casefold() for label in labels.values()
            ):
                changed_text = [
                    [
                        labels[swap[w]] if w in swap else t
                        for w, t in zip(ws, ts0, strict=True)
                    ]
                    for ws, ts0 in zip(groups, parts[1:], strict=True)
                ]
                expected = Counter(m[0] for m in markers[0])
                if (
                    mark_counts([ts_text]) != expected
                    or mark_counts(changed_text) != expected
                ):
                    continue
            # Exchange permutes members of both surface sets, so every one of
            # the four likelihoods has the same motor eligibility as the original.
            return (kind, ts, tg, chosen, None, ts_text, own), None
        for marker, lo, hi, g, i, j in hedge_plans(markers, groups):
            ts = source[:lo] + source[hi:]
            if not ts:
                continue
            tg = list(groups)
            tg[g] = groups[g][:i] + groups[g][j:]
            # This is the smallest source set and the largest target set.
            # A route here also works for the other three readings.
            cross = catalog.reachable(set(ts), targets)
            if cross:
                expected = Counter(m[0] for m in markers[0])
                expected[marker] -= 1
                target_text = list(parts[1:])
                target_text[g] = target_text[g][:i] + target_text[g][j:]
                if (
                    mark_counts([text[:lo] + text[hi:]]) != expected
                    or mark_counts(target_text) != expected
                ):
                    continue
                meta = (source[lo:hi], g, groups[g][i:j], marker, lo, i)
                return (kind, ts, tg, [], meta, text[:lo] + text[hi:], cross), None
    return None, "no_eligible_twin_with_four_routes"


def process_split(z, split, folder, cat, train_text, train_pixels):
    goal = TARGET[split]
    name = f"discofuse_v1/wikipedia/{split}.tsv"
    info = z.getinfo(name)
    size = 0
    h = sha256()
    counts = Counter()
    kinds = Counter()
    reach = Counter()
    hedges = Counter()
    groups_by_type = Counter()
    seen = set()
    accepted_originals = set()
    prefer = "hedge"
    n = 0
    with z.open(info) as member, (folder / (split + ".jsonl")).open(
        "wb"
    ) as dest, zero.packed(folder / (split + ".locators.jsonl.gz")) as loc:
        hdr = member.readline()
        h.update(hdr)
        size += len(hdr)
        zero.require(tuple(zero.split(hdr)) == zero.FIELDS, "Unexpected member fields")
        for row, raw in enumerate(member, 1):
            start = size
            h.update(raw)
            size += len(raw)
            fields = zero.split(raw)
            if len(fields) != 8:
                raise ValueError(f"Unexpected TSV width at {split} row {row}")
            s, s2, t0, t1, typ, _, _, _ = fields
            if (
                not typ.startswith("SINGLE_")
                or s2.strip()
                or not s.strip()
                or not t0.strip()
                or not t1.strip()
            ):
                counts["not_one_source_two_targets"] += 1
                continue
            text = s.split()
            norm = normalized(text)
            if norm in seen:
                counts["duplicate_normalized_source_first_target_reserved"] += 1
                continue
            seen.add(norm)
            if split == "dev" and norm in train_text:
                counts["training_normalized_source_overlap"] += 1
                continue
            parts = [text, t0.split(), t1.split()]
            if len(text) > 96 or len(parts[1]) + len(parts[2]) > 96:
                counts["over_96_words"] += 1
                continue
            if any(len(w) > 48 for ws in parts for w in ws):
                counts["over_48_cells"] += 1
                continue
            ms = [occurrences(ws) for ws in parts]
            if any(ms) and Counter(m[0] for m in ms[0]) != Counter(
                m[0] for mm in ms[1:] for m in mm
            ):
                counts["unequal_marker_counts"] += 1
                continue
            source, *groups = [[cat.surface.word(w) for w in ws] for ws in parts]
            if any(None in seq for seq in [source, *groups]):
                counts["unrenderable"] += 1
                continue
            candidate, reason = twins(source, groups, parts, ms, prefer, cat)
            if reason:
                counts[reason] += 1
                continue
            kind, ts, tg, witnesses, meta, twin_text, method = candidate
            if source == ts or groups == tg or not all(tg):
                raise ValueError("Degenerate optical twin")
            twin_norm = normalized(twin_text)
            src_ids = [cat.word_id(w) for w in source]
            ts_ids = [cat.word_id(w) for w in ts]
            optical = pixel_key(src_ids)
            twin_optical = pixel_key(ts_ids)
            if optical in accepted_originals:
                counts["duplicate_pictured_original"] += 1
                continue
            if split == "dev" and (
                twin_norm in train_text
                or optical in train_pixels
                or twin_optical in train_pixels
            ):
                counts["training_twin_or_ink_overlap"] += 1
                continue
            accepted_originals.add(optical)
            if split == "train":
                train_text.update((norm, twin_norm))
                train_pixels.update((optical, twin_optical))
            rowid = n + (TARGET["train"] if split == "dev" else 0)
            example = dict(
                id=rowid,
                kind=kind,
                src=src_ids,
                twin_src=ts_ids,
                groups=[[cat.word_id(w) for w in ws] for ws in groups],
                twin_groups=[[cat.word_id(w) for w in ws] for ws in tg],
                witnesses=[cat.word_id(w) for w in witnesses],
            )
            details = None
            if meta:
                sw, g, tw, marker, at, answer_at = meta
                example.update(
                    hedge=[cat.word_id(w) for w in sw],
                    hedge_group=g,
                    hedge_target=[cat.word_id(w) for w in tw],
                )
                details = [marker, at, g, answer_at]
                hedges[marker] += 1
            dest.write(zero.line(example))
            loc.write(
                zero.line(
                    [
                        rowid,
                        row,
                        start,
                        len(raw),
                        sha256(raw).hexdigest(),
                        norm.hex(),
                        twin_norm.hex(),
                        details,
                    ]
                )
            )
            kinds[kind] += 1
            reach[method] += 1
            groups_by_type[typ] += 1
            prefer = "exchange" if kind == "hedge" else "hedge"
            n += 1
            if n % 100000 == 0:
                print(f"{split}: {n:,} pairs from {row:,} rows", flush=True)
            if n == goal:
                break
        zero.require(
            n == goal and n + sum(counts.values()) == row,
            "Selection accounting or population differs",
        )
        stop = size
        for chunk in iter(lambda: member.read(4 << 20), b""):
            size += len(chunk)
            h.update(chunk)
        zero.require(size == info.file_size, "Truncated member")
    return dict(
        pairs=n,
        member=name,
        member_sha256=h.hexdigest(),
        member_bytes=size,
        raw_rows_scanned=row,
        selected_prefix_bytes=stop,
        excluded=dict(counts),
        kinds=dict(kinds),
        hedges=dict(hedges),
        reachability=dict(reach),
        discourse_types=dict(groups_by_type),
        distinct_pictured_originals=len(accepted_originals),
    )


def edits_definition(path):
    content = path.read_text()
    cls = next(
        node
        for node in ast.parse(content).body
        if isinstance(node, ast.ClassDef) and node.name == "Edits"
    )
    return sha256(ast.dump(cls).encode()).hexdigest()


def run():
    from scripts.natural_reason_data import glyph

    actions = ROOT / "ilm/visual_lm/discourse_actions.py"
    edit_hash = edits_definition(actions)
    code = {
        str(p.relative_to(ROOT)): zero.sha(p)
        for p in (
            Path(__file__).resolve(),
            ROOT / "ilm/visual_lm/discourse_actions.py",
            ROOT / "scripts/etym/audit_discourse_coverage.py",
            ROOT / "scripts/natural_reason_data.py",
            ROOT / "ilm/visual_lm/natural_reason.py",
            ROOT / "scripts/etym/dictionary_parts.py",
            ROOT / "scripts/etym/dictionary_stream.py",
        )
    }
    zero.require(
        zero.sha(PROTO) == PROTO_HASH
        and zero.sha(zero.RESULT) == STAGE_ZERO_HASH
        and zero.sha(zero.BANK) == zero.BANK_SHA,
        "Binding mismatch",
    )
    fr = zero.read(zero.RESULT)["freeze"]
    zero.require(
        zero.sha(zero.ZIP) == fr["archive_sha256"], "Wikipedia archive binding mismatch"
    )
    if DATA.exists():
        manifest = zero.read(DATA / "manifest.json")
        zero.require(manifest["code"] == code, "Changed preparation bindings")
        for f, v in manifest["files"].items():
            zero.require(zero.sha(DATA / f) == v, "Changed dataset file")
        publish(DATA / "manifest.json")
        return
    with TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        cat = Catalog()
        splits = {}
        train_text, train_pixels = set(), set()
        with ZipFile(zero.ZIP) as z:
            for split in TARGET:
                splits[split] = process_split(
                    z, split, folder, cat, train_text, train_pixels
                )
        zero.require(
            splits["train"]["member_sha256"] == fr["member_sha256"],
            "Official train changed",
        )
        print(
            "Both rosters selected; computing optical features",
            len(cat.words),
            flush=True,
        )
        cat.export(folder)
        files = {p.name: zero.sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
        zero.require(
            edits_definition(actions) == edit_hash, "The eight edit operators changed"
        )
        code[str(actions.relative_to(ROOT))] = zero.sha(actions)
        for name, h in code.items():
            zero.require(zero.sha(ROOT / name) == h, f"Bound source changed: {name}")
        manifest = dict(
            schema_version=1,
            edit_class_ast_sha256=edit_hash,
            protocol_sha256=PROTO_HASH,
            stage_zero_result_sha256=STAGE_ZERO_HASH,
            archive_sha256=fr["archive_sha256"],
            generation=fr["generation"],
            archive_md5=fr["archive_md5"],
            source=fr["object"],
            license="CC BY-SA 3.0",
            attribution=fr["attribution"],
            license_url="https://creativecommons.org/licenses/by-sa/3.0/",
            reference="https://aclanthology.org/N19-1348/",
            release="https://github.com/google-research-datasets/discofuse",
            bank_sha256=zero.BANK_SHA,
            code=code,
            files=files,
            splits=splits,
            train_pairs=TARGET["train"],
            dev_pairs=TARGET["dev"],
            words=len(cat.words),
            glyphs=len(cat.surface.raw),
            files_schema="JSONL id is global zero-based pair index. Word IDs address flat glyph-ID arrays on words.jsonl lines. Glyph IDs address glyphs.npy. features.npy uses natural_reason.shape on the corresponding concatenated native bitmaps. bank_ids.npy maps the original 3428 atlas positions. edits.json serializes Edits.as_dict().",
            locators_schema="One row per example: case id, one-based raw data row, zero-based byte offset including header, raw length, raw SHA256, normalized original and twin source SHA256, optional [marker,source position,clause,target position]. Positions zero-based.",
            selection="First structurally eligible target reserves NFKC/casefold/whitespace-normalized original source even if later filters fail. Keep distinct original pixels. Development originals and twins excluded against all accepted training originals and twins by normalized source and native surface sequence.",
            twins="Prefer hedge after exchange; prefer exchange after hedge. Fall back to other eligible kind. In source order delete the first whole-token occurrence of a marker present once on each side, retaining at least one source and one word per target clause. Exchange first eligible target word in each clause, each exclusive to its clause and present in source; switch all matching word images. Exclude words overlapping any registered marker from exchange.",
            cross_readings="Exchange leaves the source and target word sets invariant. For deletion, test the full original target against the smaller twin source. Shared Edits.variants supplies exactly eight choices per anchor, preserving duplicate identity paths.",
            active_cpu=list(os.sched_getaffinity(0)),
            nice=os.getpriority(os.PRIO_PROCESS, 0),
            wall_seconds=time.monotonic() - START,
            cpu_seconds=time.process_time() - CPU,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            glyph_renderer_cache_info=str(glyph.cache_info()),
        )
        zero.save(folder / "manifest.json", manifest)
        folder.replace(DATA)
        publish(DATA / "manifest.json")
        print(
            "Sealed visual pairs", zero.sha(DATA / "manifest.json"), splits, flush=True
        )


def publish(src):
    PUBLIC.parent.mkdir(exist_ok=True, parents=True)
    if PUBLIC.exists():
        zero.require(
            PUBLIC.read_bytes() == src.read_bytes(), "Public manifest already differs"
        )
        return
    with TemporaryDirectory(dir=PUBLIC.parent) as td:
        dest = Path(td) / "manifest.json"
        dest.write_bytes(src.read_bytes())
        dest.replace(PUBLIC)


if __name__ == "__main__":
    START = time.monotonic()
    CPU = time.process_time()
    WORK.mkdir(parents=True, exist_ok=True)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
    finally:
        os.close(fd)
