"""DiscoFuse Stage 0. Freeze the first eligible rows, then replay optical routes on one core."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import fcntl
import gzip
import json
import os
import re
import resource
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/discofuse_optical_training"
ZIP = ROOT / "data/discofuse/wikipedia.zip"
BANK = ROOT / "models/paired_reason_revision/atlas.zip"
PROTO = ROOT / "references/discofuse_optical_training_protocol.md"
RESULT = ROOT / "references/evidence/discofuse_optical_training/result.json"
GENERATION = "1623877415596491"
OBJECT = "https://storage.googleapis.com/gresearch/discofuse/discofuse_v1_wikipedia.zip"
MD5 = "05434808a0dd6780685a2b3a5abea672"
BANK_SHA = "13e1dcb9c5134df6156546d00d90f8eee9e94b1bfb42b995315ad6ed3f8c6d60"
PROTO_SHA = "8bd739cb880cae2a914558352b4acdc31b9a13ad456c5846fc5ea646929bcd9a"
FIELDS = (
    "coherent_first_sentence",
    "coherent_second_sentence",
    "incoherent_first_sentence",
    "incoherent_second_sentence",
    "discourse_type",
    "connective_string",
    "has_coref_type_pronoun",
    "has_coref_type_nominal",
)
ENDINGS = ("s", "es", "ed", "ing", "ly")
MARKERS = ("possibly", "probably", "perhaps", "may", "might", "said to")
PATTERNS = {
    s: re.compile(r"(?<!\w)" + s.replace(" ", r"\s+") + r"(?!\w)", re.I)
    for s in MARKERS
}
TIERS = ("page", "page_bank", "page_bank_page_edit", "also_bank_edit")
LIMIT = 100000
CELL = 1024


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f)


def file_digest(f):
    h = sha256()
    for block in iter(lambda: f.read(4 << 20), b""):
        h.update(block)
    return h.hexdigest()


def archive_hashes():
    h, m = sha256(), md5()
    with ZIP.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
            m.update(chunk)
    require(m.hexdigest() == MD5, "Archive MD5 differs from the pinned generation")
    return h.hexdigest()


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def packed(path):
    with path.open("wb") as f, gzip.GzipFile(
        filename="", mode="wb", fileobj=f, compresslevel=1, mtime=0
    ) as out:
        yield out


def line(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def split(raw):
    return raw.rstrip(b"\r\n").decode("utf8").split("\t")


def coref(s):
    if s in ("0", "0.0", "False", "false"):
        return 0
    if s in ("1", "1.0", "True", "true"):
        return 1
    raise ValueError(f"Unexpected coreference flag {s!r}")


def skip(row):
    if not row["discourse_type"].startswith("SINGLE_"):
        return "not_single"
    if row["coherent_second_sentence"].strip():
        return "second_source_nonempty"
    if not row["incoherent_first_sentence"].strip():
        return "empty_first_target"
    if not row["incoherent_second_sentence"].strip():
        return "empty_second_target"
    return None


def bindings():
    require(
        sha(PROTO) == PROTO_SHA and sha(BANK) == BANK_SHA,
        "Protocol or motor bank changed",
    )
    files = (
        Path(__file__).resolve(),
        ROOT / "scripts/natural_reason_data.py",
        ROOT / "scripts/etym/dictionary_stream.py",
        ROOT / "scripts/etym/dictionary_parts.py",
        ROOT / "ilm/visual_lm/natural_reason.py",
        ROOT / "ilm/visual_lm/grounded_ink.py",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def freeze(stage):
    inputs = bindings()
    archive = archive_hashes()
    marker = WORK / "freeze.json"
    if marker.exists():
        fr = read(marker)
        require(
            fr["code"] == inputs and fr["archive_sha256"] == archive,
            "Frozen inputs changed",
        )
        for n, v in fr["private_files"].items():
            require(sha(WORK / n) == v, "Frozen roster changed")
        return fr
    member_hash, roster_hash = sha256(), sha256()
    counts, types, flags = Counter(), Counter(), Counter()
    chosen = 0
    offset = 0
    with ZipFile(ZIP) as z:
        names = [
            m
            for m in z.namelist()
            if Path(m).name == "train.tsv" and "__MACOSX" not in m
        ]
        require(len(names) == 1, "Ambiguous unbalanced training member")
        name = names[0]
        info = z.getinfo(name)
        with z.open(info) as stream, packed(stage / "roster.tsv.gz") as roster, packed(
            stage / "locators.jsonl.gz"
        ) as locs:
            header = stream.readline()
            cols = split(header)
            require(
                len(set(cols)) == len(cols) and set(FIELDS) <= set(cols),
                f"Unexpected training header {cols!r}",
            )
            roster.write(header)
            roster_hash.update(header)
            member_hash.update(header)
            offset = len(header)
            for number, raw in enumerate(stream, 1):
                pos = offset
                offset += len(raw)
                member_hash.update(raw)
                parts = split(raw)
                if len(parts) != len(cols):
                    counts["field_count_" + str(len(parts))] += 1
                    continue
                row = dict(zip(cols, parts, strict=True))
                reason = skip(row)
                if reason:
                    counts[reason] += 1
                    continue
                flags[(row[FIELDS[-2]], row[FIELDS[-1]])] += 1
                for field in FIELDS[-2:]:
                    coref(row[field])
                types[row["discourse_type"]] += 1
                roster.write(raw)
                roster_hash.update(raw)
                locs.write(line([number, pos, len(raw), sha256(raw).hexdigest()]))
                chosen += 1
                if chosen == LIMIT:
                    break
            require(
                chosen == LIMIT and sum(counts.values()) + chosen == number,
                "Selection count mismatch",
            )
            consumed = offset
            for block in iter(lambda: stream.read(4 << 20), b""):
                member_hash.update(block)
                offset += len(block)
            require(offset == info.file_size, "Incomplete training member")
    private = {n: sha(stage / n) for n in ("roster.tsv.gz", "locators.jsonl.gz")}
    fr = dict(
        protocol_sha256=PROTO_SHA,
        code=inputs,
        object=OBJECT,
        generation=GENERATION,
        archive_md5=MD5,
        archive_sha256=archive,
        archive_bytes=ZIP.stat().st_size,
        member=name,
        member_bytes=offset,
        member_crc32=f"{info.CRC:08x}",
        member_sha256=member_hash.hexdigest(),
        roster_sha256=roster_hash.hexdigest(),
        private_files=private,
        fields=cols,
        additional_fields=[c for c in cols if c not in FIELDS],
        roster_rows=chosen,
        raw_rows_scanned=number,
        prefix_bytes=consumed,
        skipped_first_reason=dict(counts),
        discourse_types=types,
        flags_as_published={p + " / " + n: v for (p, n), v in flags.items()},
        bank_sha256=BANK_SHA,
        attribution="DiscoFuse Wikipedia, Mor Geva, Eric Malmi, Idan Szpektor and Jonathan Berant (2019), from Wikipedia contributors. CC BY-SA 3.0.",
        eligibility="First 100000 SINGLE_ training records with empty second source and two nonempty targets. Original whitespace tokens. All selected rows remain in the denominator.",
        routes="Page copy, exact bank, then one edit of a page word. Additional bank-anchored reachability reported separately. Unicode P punctuation at either edge; ASCII initial case exchange; right-edge s/es/ed/ing/ly insertion or deletion. Require at least one retained lexical letter or number, counting the recased letter. Introduced glyphs require native bank/page addresses. No chaining.",
        marker_rule="Case-insensitive word boundaries. Count occurrences per sentence; any decrease of a source marker excludes the pair. Also report marker types that disappear entirely.",
        offsets="One-based original training data row, zero-based uncompressed member byte offset including header, raw line length including terminator, SHA-256 of raw line.",
        roster_hash_definition="Uncompressed original TSV header followed by the complete raw bytes of the selected lines in original order.",
    )
    save(stage / "freeze.json", fr)
    for n in private:
        (stage / n).replace(WORK / n)
    (stage / "freeze.json").replace(marker)
    print(
        "Roster frozen",
        fr["roster_sha256"],
        "header",
        cols,
        "skips",
        dict(counts),
        flush=True,
    )
    return fr


def marker_counts(source, targets):
    before = {k: len(p.findall(source)) for k, p in PATTERNS.items()}
    after = {k: sum(len(p.findall(t)) for t in targets) for k, p in PATTERNS.items()}
    return before, after


class Surface:
    """Compact integer IDs intern full native glyph bytes, with exact equality."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.raw = []
        self.ids = {}
        self.char = lru_cache(maxsize=8192)(self._char)
        self.word = lru_cache(maxsize=32768)(self._word)

    def atom(self, g):
        if g not in self.ids:
            require(len(g) == CELL, "Incomplete native glyph")
            self.ids[g] = len(self.raw)
            self.raw.append(g)
        return self.ids[g]

    def _char(self, c):
        try:
            g = self.renderer(c)
        except ValueError as e:
            if "No installed font contains" not in str(e):
                raise
            return None
        if not any(g):
            return None
        return self.atom(g)

    def _word(self, s):
        seq = []
        for c in s:
            g = self.char(c)
            if g is None:
                return None
            seq.append(g)
        return tuple(seq) if seq else None


class Store:
    def __init__(self, words, punctuation):
        self.words = words
        self.address = {}
        self.glyph = {}
        self.deletion = {}
        for i, w in enumerate(words):
            if not w:
                continue
            self.address.setdefault(w, i)
            for j, g in enumerate(w):
                self.glyph.setdefault(g, (i, j))
            if len(w) > 1:
                if w[0] in punctuation:
                    self.deletion.setdefault(w[1:], (i, "drop_left", 1))
                if w[-1] in punctuation:
                    self.deletion.setdefault(w[:-1], (i, "drop_right", 1))


def anchored(target, text, store, tag, intro, ending, swap, marks):
    # Each candidate is an independently replayable native route. The target
    # supplies the requested form; it never supplies any emitted motor pixels.
    def insertion(stem, op, atoms):
        if stem in store.address and all(a in intro for a in atoms):
            return [tag, store.address[stem], op, [intro[a] for a in atoms]]

    def lexical(t):
        return any(c.isalnum() for c in t)

    if not lexical(text):
        return None
    if text[0] in swap and target:
        other = swap[text[0]]
        trial = insertion((other,) + target[1:], "case", target[:1])
        if trial:
            return trial
    if target[0] in marks and lexical(text[1:]):
        trial = insertion(target[1:], "add_left", target[:1])
        if trial:
            return trial
    if target[-1] in marks and lexical(text[:-1]):
        trial = insertion(target[:-1], "add_right", target[-1:])
        if trial:
            return trial
    if target in store.deletion:
        i, op, n = store.deletion[target]
        return [tag, i, op, n]
    for label, e in ending:
        n = len(e)
        if len(target) > n and target[-n:] == e and lexical(text[:-n]):
            trial = insertion(target[:-n], "add_" + label, e)
            if trial:
                return trial
        base = target + e
        if base in store.address:
            return [tag, store.address[base], "drop_" + label, n]
    return None


def replay(route, stores):
    tag, i, *edit = route
    base = stores[tag].words[i]
    if not edit:
        return base
    op, arg = edit
    if op.startswith("drop_"):
        return base[arg:] if op == "drop_left" else base[:-arg]
    added = tuple(stores[t].words[k][j] for t, k, j in arg)
    if op == "case":
        return added + base[1:]
    if op == "add_left":
        return added + base
    return base + added


def group_summary():
    return Counter()


def summarized(c):
    res = dict(
        cases=c["cases"],
        target_words=c["words"],
        source_marker_cases=c["has_marker"],
        loses_all_markers=c["loses_all"],
        loses_marker_type=c["loses_type"],
        loses_marker_occurrence=c["loses_occurrence"],
        unrenderable_source_cases=c["bad_source"],
        unrenderable_target_cases=c["bad_target"],
        tiers={},
    )
    for t in TIERS:
        ok = c[t + "_whole"]
        eligible = c[t + "_admitted"]
        res["tiers"][t] = dict(
            complete=ok,
            complete_rate=ok / c["cases"],
            missed_words=c[t + "_missed"],
            missed_word_rate=c[t + "_missed"] / c["words"],
            marker_retaining_complete=eligible,
            admission_rate=eligible / c["cases"],
        )
    return res


def audit(stage, fr):
    from scripts.natural_reason_data import glyph

    surface = Surface(glyph)
    with ZipFile(BANK) as z:
        names = sorted(z.namelist())
        require(
            names == [f"{i:06d}.ink" for i in range(1, 3429)],
            "Expected frozen 3428-entry atlas",
        )
        words = []
        for name in names:
            blob = z.read(name)
            require(blob and len(blob) % CELL == 0, "Malformed bank word")
            words.append(
                tuple(
                    surface.atom(blob[j : j + CELL]) for j in range(0, len(blob), CELL)
                )
            )
        require(
            len(set(words)) == 3428 and len(surface.raw) == 172, "Atlas contents differ"
        )
    # Fix the optical punctuation category before examining any target row.
    marks = {
        g
        for i in range(sys.maxunicode + 1)
        if unicodedata.category(c := chr(i)).startswith("P")
        and (g := surface.char(c)) is not None
    }
    bank = Store(words, marks)
    endings = [(s, surface.word(s)) for s in ENDINGS]
    swap = {
        c: surface.char(c.swapcase())
        for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    }
    require(
        all(e for _, e in endings) and all(v is not None for v in swap.values()),
        "Cannot render operation table",
    )
    bank_intro = {a: ("b", i, j) for a, (i, j) in bank.glyph.items()}
    overall = group_summary()
    groups = defaultdict(group_summary)
    routes = Counter()
    markers = defaultdict(Counter)
    type_counts = Counter()
    roster_hash = sha256()
    passed = 0
    render_fail = Counter()
    with gzip.open(WORK / "roster.tsv.gz", "rb") as src, gzip.open(
        WORK / "locators.jsonl.gz", "rb"
    ) as loc, packed(stage / "routes.jsonl.gz") as out:
        hdr = src.readline()
        cols = split(hdr)
        roster_hash.update(hdr)
        for index, (raw, locator) in enumerate(zip(src, loc, strict=True)):
            roster_hash.update(raw)
            raw_no, offset, length, raw_sha = json.loads(locator)
            require(
                len(raw) == length and sha256(raw).hexdigest() == raw_sha,
                "Raw locator mismatch",
            )
            r = dict(zip(cols, split(raw), strict=True))
            typ = r["discourse_type"]
            p, n = (coref(r[k]) for k in FIELDS[-2:])
            source = r[FIELDS[0]]
            target_texts = [r[k] for k in FIELDS[2:4]]
            target_tokens = [t.split() for t in target_texts]
            own = source.split()
            page_words = [surface.word(w) for w in own]
            bad_source = not own or None in page_words
            page = Store(page_words, marks)
            stores = {"p": page, "b": bank}
            intro = bank_intro | {
                a: ("p", i, j)
                for a, (i, j) in page.glyph.items()
                if a not in bank_intro
            }
            before, after = marker_counts(source, target_texts)
            lost_type = any(before[k] and not after[k] for k in MARKERS)
            lost = any(after[k] < before[k] for k in MARKERS)
            has = any(before.values())
            loses_all = has and not any(after.values())
            for k in MARKERS:
                c = markers[k]
                c["source_pages"] += bool(before[k])
                c["source_occurrences"] += before[k]
                c["lost_entirely_pages"] += bool(before[k] and not after[k])
                c["lost_occurrences"] += max(0, before[k] - after[k])
                c["decreased_pages"] += after[k] < before[k]
            row = Counter(
                cases=1,
                bad_source=int(bad_source),
                has_marker=int(has),
                loses_all=int(loses_all),
                loses_type=int(lost_type),
                loses_occurrence=int(lost),
            )
            hist = [0] * 5
            bad_target = False
            saved = []
            for sentence in target_tokens:
                events = []
                for text in sentence:
                    target = surface.word(text)
                    route = None
                    tier = 4
                    if target is None:
                        bad_target = True
                    elif not bad_source:
                        if target in page.address:
                            route = ["p", page.address[target]]
                            tier = 0
                        elif target in bank.address:
                            route = ["b", bank.address[target]]
                            tier = 1
                        else:
                            route = anchored(
                                target, text, page, "p", intro, endings, swap, marks
                            )
                            if route:
                                tier = 2
                            else:
                                route = anchored(
                                    target, text, bank, "b", intro, endings, swap, marks
                                )
                                if route:
                                    tier = 3
                    if route:
                        require(
                            replay(route, stores) == target,
                            "Optical route replay differs",
                        )
                        routes[
                            route[0] + "/" + (route[2] if len(route) > 2 else "copy")
                        ] += 1
                    else:
                        routes["unsupported"] += 1
                    events.append(route)
                    hist[tier] += 1
                saved.append(events)
            row["words"] = sum(hist)
            row["bad_target"] = int(bad_target)
            for j, t in enumerate(TIERS):
                missed = sum(hist[j + 1 :])
                row[t + "_missed"] = missed
                row[t + "_whole"] = int(not missed)
                row[t + "_admitted"] = int(not missed and not lost)
            accepted = bool(row[TIERS[2] + "_admitted"])
            passed += accepted
            if bad_source or bad_target:
                for token in own + sum(target_tokens, []):
                    for ch in token:
                        if surface.char(ch) is None:
                            render_fail[f"U+{ord(ch):04X}"] += 1
            out.write(
                line(
                    [
                        index,
                        raw_no,
                        offset,
                        accepted,
                        saved,
                        [before[k] - after[k] for k in MARKERS],
                    ]
                )
            )
            overall.update(row)
            type_counts[typ] += 1
            for key in (
                ("type", typ),
                ("pronoun", str(p)),
                ("nominal", str(n)),
                ("flags", f"{p},{n}"),
                ("type_flags", f"{typ}|{p},{n}"),
            ):
                groups[key].update(row)
    require(
        overall["cases"] == LIMIT
        and type_counts == fr["discourse_types"]
        and roster_hash.hexdigest() == fr["roster_sha256"],
        "Audit did not consume the frozen roster",
    )
    require(sum(routes.values()) == overall["words"], "Route count mismatch")
    result = dict(
        freeze=fr,
        freeze_sha256=sha(WORK / "freeze.json"),
        overall=summarized(overall),
        stratified={
            name: {
                v: summarized(c) for (k, v), c in sorted(groups.items()) if k == name
            }
            for name in ("type", "pronoun", "nominal", "flags", "type_flags")
        },
        markers=markers,
        unrenderable_glyph_occurrences=render_fail,
        first_supporting_route_occurrences=routes,
        private_routes_sha256=sha(stage / "routes.jsonl.gz"),
        motor_words=len(bank.words),
        motor_glyphs=len(bank.glyph),
        punctuation_optical_shapes=len(marks),
        audited=LIMIT,
        admitted=passed,
        threshold=50000,
        proceed=passed >= 50000,
        route_format="Private row: roster index, raw TSV row, raw byte offset, primary admissibility, two lists of target-position routes, six source-minus-target marker counts. A route records bank/page word address, operation and deletion length or inserted bitmap addresses (bank/page, word, cell); all addresses zero-based. Null means unavailable. First available route in tier order.",
        unsupported_policy="Any unrenderable source word makes the entire case unavailable; an unrenderable target word is a miss and prevents pair admission. Include these cases in all denominators.",
        cache_words=32768,
        nice=os.getpriority(os.PRIO_PROCESS, 0),
        affinity=sorted(os.sched_getaffinity(0)),
        wall_seconds=time.monotonic() - START,
        cpu_seconds=time.process_time() - CPU_START,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    save(stage / "result.json", result)
    (stage / "routes.jsonl.gz").replace(WORK / "routes.jsonl.gz")
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    (stage / "result.json").replace(RESULT)
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("phase", choices=("freeze", "run"), default="run", nargs="?")
    phase = args.parse_args().phase
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RESULT.exists():
            raise FileExistsError("Sealed Stage 0 result already exists")
        with TemporaryDirectory(dir=WORK) as tmp:
            st = Path(tmp)
            fr = freeze(st)
            if phase == "run":
                r = audit(st, fr)
                print(
                    json.dumps(
                        {
                            k: r[k]
                            for k in ("audited", "admitted", "proceed", "wall_seconds")
                        }
                    )
                )
    finally:
        os.close(fd)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    START = time.monotonic()
    CPU_START = time.process_time()
    main()
