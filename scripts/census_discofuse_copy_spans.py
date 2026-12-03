"""Training-only native opening census. Run with python -m scripts.census_discofuse_copy_spans."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import os
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/discofuse_paired_writer/data"
MANIFEST = ROOT / "references/evidence/discofuse_paired_writer/manifest.json"
MANIFEST_SHA = "4af455aa29be725cda15a50f562933c2d23c96685b4ad4b527f9b763dba8c9bf"
OUT = ROOT / "references/evidence/discofuse_copy_spans/census.json"
TIERS = ("plain", "punctuation", "partial")
VP = "SINGLE_VP_COORD"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def first_cut(s, f, words, period, marks):
    c = len(f) - 1
    if 1 <= c < len(s) and f[-1] == period and f[:-1] == s[:c]:
        return "plain", c

    # Compare the lexical base of the last target word at its original boundary.
    last = words[f[-1]]
    c = len(f)
    if last[-1] in marks:
        last = last[:-1]
        if not last:
            c -= 1
            if c:
                last = words[f[c - 1]]
    if 1 <= c < len(s) and f[:c-1] == s[:c-1]:
        source_end = words[s[c - 1]]
        if source_end == last or (source_end[-1] in marks and source_end[:-1] == last):
            return "punctuation", c

    # Censor the first target at its first mismatch. Never license a changed
    # second-target word or count this as exact first-clause reproduction.
    size = len(f) - int(len(words[f[-1]]) == 1 and words[f[-1]][0] in marks)
    c = 0
    while c < min(size, len(s) - 1) and s[c] == f[c]:
        c += 1
    if c >= 3 and 2 * c >= size:
        return "partial", c
    return "none", None


def opening(s, g, c):
    """Longest legal suffix, best matching opening length and leftmost such address."""
    n, m = len(s), len(g)
    suffix = 0
    while suffix < min(n - c, m) and s[n-1-suffix] == g[m-1-suffix]:
        suffix += 1
    r, k = n - suffix, m - suffix
    matched, at = 0, 0
    if suffix and k:
        for b in range(r):
            if s[b] != g[0]:
                continue
            j = 1
            while j < k and b + j < r and s[b+j] == g[j]:
                j += 1
            if j > matched:
                matched, at = j, b
            if j == k:
                break
    return r, k, matched, at


def possible_multi(s, g, k, minimum_suffix):
    # For ANY legal copy, b + k' <= r' iff b <= len(s) - len(g).
    # If a longer copy works, the shortest admissible k' works at the same b.
    size = max(2, k)
    return len(g) - size >= minimum_suffix and any(
        s[b:b+size] == g[:size] for b in range(len(s) - len(g) + 1)
    )


def band_source(s, the, conjunction):
    return s[0] == the and conjunction in s[2:-1]


class Counts:
    def __init__(self):
        self.count = Counter()
        self.lengths = Counter()
        self.copied = Counter()
        self.multi = set()
        self.types = set()
        self.at_one = Counter()

    def record(self, s, g, c, analysis, labels):
        r, k, match, at = analysis
        self.count["aligned"] += 1
        self.lengths[k] += 1
        if k and match:
            decision = "stopped" if k == 1 else "continued" if match >= 2 else "departed"
            self.at_one[decision] += 1
        if k != match:
            return
        self.copied[k] += 1
        if k < 2:
            return
        span = tuple(g[:k])
        self.multi.add(span)
        self.types.update(span)
        self.count["multi"] += 1
        self.count["multi_in_retained_first"] += at + k <= c
        self.count["multi_from_source_start_in_first"] += at == 0 and k <= c
        self.count["multi_with_two_distinct_lexical_words"] += len({
            token for token, spelling in zip(span, labels) if any(ch.isalnum() for ch in spelling)
        }) >= 2

    def summary(self):
        return dict(self.count, opening_lengths=dict(self.lengths), copied_lengths=dict(self.copied),
                    distinct_multi_openings=len(self.multi), distinct_words_in_multi=len(self.types),
                    after_one_matching_word=dict(self.at_one))


def byte_check(s, f, g, tier, c, result, words, pixels, period, marks):
    """Independent enumeration on unpacked word bitmaps, including nonmatches."""
    def bitmap(i):
        return b"".join(pixels[ch] for ch in words[i])

    def prep(seq):
        return [bitmap(i) for i in seq]

    src, first, second = map(prep, (s, f, g))
    dot = bitmap(period)
    require((tier == "plain") == (
        1 <= len(first)-1 < len(src) and first == src[:len(first)-1] + [dot]
    ), "Direct first-clause replay")
    mark_bytes = {pixels[i] for i in marks}
    if tier == "punctuation":
        require(first[:c-1] == src[:c-1], "Licensed prefix replay")
        target = first[-1]
        if target[-1024:] in mark_bytes:
            target = target[:-1024]
        if not target:
            target = first[-2]
        source = src[c-1]
        require(target == source or (source[-1024:] in mark_bytes and target == source[:-1024]),
                "Licensed terminal mark replay")
    if tier == "partial":
        require(first[:c] == src[:c], "Partial prefix replay")
    if c is None:
        return
    r, k, match, at = result
    resumes = [i for i in range(c, len(src)) if second[-(len(src)-i):] == src[i:]]
    expected = min(resumes, default=len(src))
    require(expected == r and len(second) - (len(src)-r) == k, "Suffix replay")
    if resumes:
        best = max((j for j in range(k+1) if any(
            src[b:b+j] == second[:j] for b in range(r-j+1))), default=0)
        require(best == match and src[at:at+match] == second[:match] and at+match <= r,
                "Opening bitmap replay")
        if match == k:
            require(src[at:at+k] + src[r:] == second, "Full second-clause replay")
        for threshold in {1, max(3, (len(g)+1)//2)}:
            any_multi = any(
                len(src)-i >= threshold and len(second)-(len(src)-i) >= 2
                and any(src[b:i][:len(second)-(len(src)-i)] + src[i:] == second
                        for b in range(i)) for i in resumes
            )
            require(any_multi == possible_multi(s, g, k, threshold), "Alternative cut replay")


def files_and_catalog():
    import numpy as np
    from scripts.etym.dictionary_stream import tile

    require(file_sha(MANIFEST) == MANIFEST_SHA, "Prepared manifest binding")
    manifest = json.loads(MANIFEST.read_bytes())
    names = ("train.jsonl", "train.locators.jsonl.gz", "glyphs.npy", "words.jsonl")
    hashes = {name: file_sha(DATA / name) for name in names}
    require(all(manifest["files"][n] == h for n, h in hashes.items()), "Prepared input SHA")
    arr = np.load(DATA / "glyphs.npy", allow_pickle=False)
    require(arr.dtype == np.uint8 and arr.shape == (manifest["glyphs"], 32, 32), "Glyph format")
    pixels = [a.tobytes() for a in arr]
    index = {raw: i for i, raw in enumerate(pixels)}
    require(len(index) == len(pixels) and all(any(raw) for raw in pixels), "Glyph ink bijection")
    with (DATA / "words.jsonl").open("rb") as stream:
        words = [tuple(json.loads(line)) for line in stream]
    lookup = {w: i for i, w in enumerate(words)}
    require(len(lookup) == len(words) == manifest["words"], "Word ink bijection")
    require(all(w and min(w) >= 0 and max(w) < len(pixels) for w in words), "Invalid word")

    def ascii_word(s):
        return tuple(index[tile(ch).tobytes()] for ch in s)

    marks = {ascii_word(ch)[0] for ch in ".,;:!?"}
    literals = [lookup[ascii_word(s)] for s in (".", "The", "and")]
    return manifest, hashes, words, pixels, marks, literals


def joined_rows(member, train, locators):
    from scripts.etym.audit_discourse_coverage import FIELDS, split

    header = member.readline()
    require(tuple(split(header)) == FIELDS, "Training TSV layout")
    position = len(header)
    ordinal = 0
    for i, (line, loc) in enumerate(zip_longest(train, locators)):
        require(line is not None and loc is not None, "Locator stream length")
        row = json.loads(line)
        idx, number, offset, size, digest, *_ = json.loads(loc)
        require(row["id"] == idx == i and number > ordinal, "Training join order")
        while ordinal < number:
            start = position
            raw = member.readline()
            require(raw, "Premature training TSV end")
            position += len(raw)
            ordinal += 1
        require((offset, size) == (start, len(raw)) and sha256(raw).hexdigest() == digest,
                "Training TSV row binding")
        fields = split(raw)
        yield row, number, digest, fields


def run():
    started = time.monotonic()
    manifest, hashes, words, pixels, marks, (dot, the, conjunction) = files_and_catalog()
    train_info = manifest["splits"]["train"]
    overall, cuts, broad, broad_by_type = Counter(), Counter(), Counter(), defaultdict(Counter)
    strata, bands = defaultdict(Counts), defaultdict(Counter)
    overlap = defaultdict(lambda: defaultdict(set))
    examples = {}
    audited = Counter()
    action_digest = sha256()
    with ZipFile(ROOT / "data/discofuse/wikipedia.zip") as archive, archive.open(
        "discofuse_v1/wikipedia/train.tsv") as member, (DATA / "train.jsonl").open("rb") as train, gzip.open(
            DATA / "train.locators.jsonl.gz", "rb") as locators:
        for row, ordinal, raw_sha, fields in joined_rows(member, train, locators):
            i, s = row["id"], row["src"]
            f, g = row["groups"]
            typ = fields[4]
            labels = fields[3].split()
            require(len(labels) == len(g) and len(fields) == 8 and not fields[1], "Original alignment")
            overall[typ] += 1
            band = band_source(s, the, conjunction)
            hits = {"rows": 1, "source_The": int(s[0] == the), "band_source": int(band),
                    "first_word_anywhere": int(g[0] in s),
                    "first_two_anywhere": int(len(g) >= 2 and any(
                        w == g[0] and s[b+1] == g[1] for b, w in enumerate(s[:-1])))}
            broad.update(hits)
            broad_by_type[typ].update(hits)
            tier, c = first_cut(s, f, words, dot, marks)
            cuts[tier] += 1
            analysis = None
            categories = []
            if c is not None:
                analysis = opening(s, g, c)
                r, k, match, at = analysis
                suff = len(s) - r
                if suff:
                    for name, minimum in (("any", 1), ("sufficient", max(3, (len(g)+1)//2))):
                        if suff < minimum:
                            continue
                        alt = possible_multi(s, g, k, minimum)
                        for group in ("all", typ):
                            counts = strata[tier, name, group]
                            counts.record(s, g, c, analysis, labels)
                            counts.count["any_legal_multi"] += alt
                    if suff >= 3 and 2*suff >= len(g):
                        if k >= 2 and match == k:
                            categories.append(tier + "_multi")
                        if k > match >= 1:
                            categories.append(tier + "_departed")
                        if band and c >= 2 and conjunction in s[c:r]:
                            for group in ("all", typ):
                                bcounts = bands[tier, group]
                                bcounts["eligible"] += 1
                                if k == match and at == 0 and 1 <= k <= c:
                                    label = "stop_at_The" if k == 1 else "copy_The_plus"
                                    bcounts[label] += 1
                                    bcounts["copy_exactly_two"] += k == 2
                                    overlap[tier, group][label].add(s[1])
                                    if group == "all":
                                        categories.append(tier + "_band_" + label)
            action_digest.update((json.dumps([i,tier,c,analysis], separators=(",", ":"))+"\n").encode())
            new = [key for key in categories if key not in examples]
            if i % 1024 == 0 or new:
                byte_check(s, f, g, tier, c, analysis, words, pixels, dot, marks)
                audited["families"] += 1
                audited["systematic"] += i % 1024 == 0
                for key in new:
                    examples[key] = dict(id=i, release_row=ordinal, release_row_sha256=raw_sha,
                                         discourse_type=typ, cut=c, resume=r, opening_length=k,
                                         leftmost_best=at, matched_length=match,
                                         opening_spelling=labels[:k], resume_spelling=labels[k])
            if (i+1) % 250000 == 0:
                print(f"{i+1:,} training families", flush=True)
    require(dict(overall) == train_info["discourse_types"] and sum(cuts.values()) ==
            manifest["train_pairs"] == 1000000, "Training denominator")
    band_report = {}
    for key, cnt in bands.items():
        stops, continuations = (overlap[key][label] for label in ("stop_at_The", "copy_The_plus"))
        band_report["/".join(key)] = dict(cnt, distinct_second_words_stop=len(stops),
            distinct_second_words_continue=len(continuations), shared_second_words=len(stops & continuations))
    receipt = dict(manifest_sha256=MANIFEST_SHA, inputs_sha256=hashes, train_member=train_info["member"],
                   checked_release_rows=sum(overall.values()), distinct_catalog_words=len(words),
                   distinct_32x32_bitmaps=len(pixels), cut_counts=cuts, broad=broad, broad_by_type=broad_by_type,
                   strata={"/".join(key): obj.summary() for key, obj in strata.items()},
                   band_like=band_report, bitmap_replays=audited, first_witnesses=examples,
                   ordered_analysis_sha256=action_digest.hexdigest(), script_sha256=file_sha(Path(__file__)),
                   elapsed_seconds=time.monotonic()-started, cpu_seconds=time.process_time(),
                   cpu_affinity=sorted(os.sched_getaffinity(0)), address_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.with_suffix(".tmp").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    OUT.with_suffix(".tmp").replace(OUT)


if __name__ == "__main__":
    require(not OUT.exists(), "Census already exists")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    run()
