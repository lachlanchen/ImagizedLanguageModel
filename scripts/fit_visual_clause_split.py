"""Train literal and source-bound split operations from the pinned WikiSplit train archive."""

import os
import resource

if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 8 * 1024**3 if hard == resource.RLIM_INFINITY else min(hard, 8 * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
import gzip
from hashlib import sha1, sha256
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.clause_split import ClauseSplitter, canonical
from ilm.visual_lm.natural_reason import CELL, picture, read_runs, row_picture
from ilm.visual_lm.optical_rewrite import member, optical_words
from scripts.natural_reason_data import FONTS, ROOT, glyph, word

DATA = ROOT / "data/wiki_split_source"
MODEL = ROOT / "models/visual_clause_split"
WORK = ROOT / "artifacts/visual_clause_split/training"
FIT = ROOT / "references/evidence/visual_clause_split/fit.json"
RANKING = ROOT / "references/visual_clause_split_ranking.md"
PROTOCOL = ROOT / "references/visual_clause_split_protocol.md"
UPSTREAM = "80f5bddf42d1a68201b7b107ee4b8d86d82e9fde"
BLOBS = {"train.tsv.zip": "96a849da444a62400d0e6063eb31acaf5316a5b1",
         "tune.tsv": "feb50fbc1196b6ee0515a57b9a294dbbbe31dddd"}
COUNT = 100_000


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(path):
    blob = sha1(f"blob {path.stat().st_size}\0".encode())
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            blob.update(chunk)
            h.update(chunk)
    if blob.hexdigest() != BLOBS[path.name]:
        raise ValueError(f"Unexpected WikiSplit Git blob: {path.name}")
    return h.hexdigest()


def family(source):
    return sha256(" ".join(source.casefold().split()).encode()).digest()


def exclusions():
    groups, lines, col = set(), 0, sha256()
    with (DATA / "tune.tsv").open("rb") as f:
        for line in f:
            tab = line.index(b"\t")
            first = line[:tab]
            groups.add(family(first.decode()))
            col.update(first + b"\n")
            lines += 1
    return groups, dict(rows=lines, families=len(groups), first_column_sha256=col.hexdigest())


def pack(items):
    return struct.pack(f"<{len(items)}i", *items)


def unpack(raw):
    return struct.unpack(f"<{len(raw)//4}i", raw)


class UnsupportedInk(Exception):
    pass


@lru_cache(maxsize=8192)
def unavailable(ch):
    try:
        if any(glyph(ch)):
            return None
        return f"blank U+{ord(ch):04X}"
    except ValueError as exc:
        if "No installed font contains" not in str(exc):
            raise
        return f"unsupported U+{ord(ch):04X}"


class Words:
    """One digest per distinct training spelling; only the shared bounded LRU retains bitmaps."""

    def __init__(self):
        self.ids = {}
        self.by_hash = {}
        self.names = [None]
        self.hashes = [None]
        self.widths = [0]
        self.failures = {}

    def get(self, text):
        if text in self.ids:
            return self.ids[text]
        if text in self.failures:
            raise UnsupportedInk(self.failures[text])
        for ch in text:
            problem = unavailable(ch)
            if problem:
                self.failures[text] = problem
                raise UnsupportedInk(problem)
        ink = word(text)
        h = sha256(ink).digest()
        idx = self.by_hash.get(h)
        if idx is None:
            idx = len(self.names)
            self.by_hash[h] = idx
            self.hashes.append(h)
            self.names.append(text)
            self.widths.append(len(ink) // CELL**2)
        elif word(self.names[idx]) != ink:
            raise ValueError("Word-image hash collision")
        self.ids[text] = idx
        return idx

    def ink(self, ids):
        return [word(self.names[i]) for i in ids]


def alignment(src, dst):
    a = 0
    while a < min(len(src), len(dst)) and src[a] == dst[a]:
        a += 1
    suffix = 0
    while suffix < min(len(src), len(dst))-a and src[-1-suffix] == dst[-1-suffix]:
        suffix += 1
    b, end = len(src)-suffix, len(dst)-suffix
    mid = dst[a:end]
    if a < 3 or suffix < 3:
        return "short_flank", None
    if b-a > 8 or len(mid) > 12 or mid.count(0) != 1:
        return "middle_limits", None
    return "eligible", (a, b, mid)


def bound_action(src, a, mid, words):
    first = mid.index(0) + 1
    for n in range(min(4, len(mid)-first, a), 0, -1):
        for j in range(first, len(mid)-n+1):
            target = mid[j:j+n]
            if all(words.widths[v] < 2 for v in target):
                continue
            for k in range(a-n, max(0, a-32)-1, -1):
                if src[k:k+n] == target:
                    distance = a-k if k else 0
                    instruction = -(distance*4+n)
                    return mid[:j] + [instruction] + mid[j+n:], target
    return [], []


def png_member(z, name, im):
    f = BytesIO()
    im.save(f, format="PNG", compress_level=1)
    data = f.getvalue()
    member(z, name, data)
    with Image.open(BytesIO(data)) as recovered:
        return read_runs(recovered), sha256(data).hexdigest()


def preview(z, key, src, sentences):
    prefix, h = png_member(z, key + "/source.png", picture(src))
    assert [w for row in prefix for w in row] == src
    lines = []
    for i, sentence in enumerate(sentences):
        if i:
            lines.append([])
        lines.extend(read_runs(picture(sentence)))
    restored, out = png_member(z, key + "/answer.png", row_picture(lines))
    observed = [[]]
    for row in restored:
        if row:
            observed[-1].extend(row)
        else:
            observed.append([])
    assert observed == sentences
    return dict(source=h, answer=out)


def setup(db):
    db.execute("PRAGMA cache_size=-32768")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("""CREATE TABLE votes(k BLOB, family INTEGER, literal BLOB, bound BLOB, sample BLOB,
                PRIMARY KEY(k,family,literal,bound,sample)) WITHOUT ROWID""")
    db.execute("CREATE TABLE probe(rank INTEGER PRIMARY KEY, src BLOB)")


def collect(tmp, db, excluded, words):
    tally, status, errors = Counter(), Counter(), Counter()
    families, seen = {}, set()
    sample_hashes = {}
    selected_hash = sha256()
    with ZipFile(DATA / "train.tsv.zip") as upstream, upstream.open("train.tsv") as raw, \
            gzip.open(tmp / "rows.jsonl.gz", "wt", encoding="utf-8") as ledger, \
            ZipFile(tmp / "roundtrips.zip", "w") as images:
        for index, line in enumerate(raw, 1):
            tally["release_rows_read"] += 1
            row = line.rstrip(b"\r\n")
            first, tab, second = row.partition(b"\t")
            group = family(first.decode())
            if group in excluded:
                tally["tune_source_exclusions"] += 1
                continue
            ident = sha256(row).digest()
            if ident in seen:
                tally["duplicate_full_rows"] += 1
                continue
            seen.add(ident)
            selected_hash.update(ident)
            rank = len(seen)
            fam = families.setdefault(group, len(families)+1)
            rec = dict(rank=rank, release_row=index, row_sha256=ident.hex(), family=group.hex(), family_id=fam)
            src_tokens = first.decode().split()
            sentences = [s.split() for s in second.decode().split("<::::>")]
            target_n = sum(map(len, sentences))
            rec.update(source_tokens=len(src_tokens), target_tokens=target_n)
            if not tab or b"\t" in second or len(sentences) != 2:
                why = "invalid_delimiter"
            elif not src_tokens or not all(sentences):
                why = "empty_sentence"
            elif max(len(src_tokens), target_n) > 100:
                why = "word_limit"
            else:
                try:
                    src = [words.get(t) for t in src_tokens]
                    ys = [[words.get(t) for t in s] for s in sentences]
                except UnsupportedInk as exc:
                    why = "unrenderable_ink"
                    rec["first_ink_error"] = str(exc)
                    errors[str(exc)] += 1
                else:
                    why, cut = alignment(src, ys[0] + [0] + ys[1])
                    if cut:
                        a, b, mid = cut
                        bound, example = bound_action(src, a, mid, words)
                        if bound:
                            tally["alignments_with_bound_copy"] += 1
                            db.execute("INSERT INTO probe VALUES (?,?)", (rank, pack(src)))
                        old = src[a:b]
                        literal, copy, sample = pack(mid), pack(bound), pack(example)
                        rows = []
                        for l in range(3):
                            for r in range(3):
                                if l or r or old:
                                    k = pack([l, len(old), *src[a-l:b+r]])
                                    rows.append((k, fam, literal, copy, sample))
                        db.executemany("INSERT OR IGNORE INTO votes VALUES (?,?,?,?,?)", rows)
                        rec.update(splice=a, consumed=b-a, literal=mid, bound=bound)
                        if len(sample_hashes) < 16:
                            sample_hashes[rank] = preview(images, str(rank), words.ink(src),
                                                          [words.ink(s) for s in ys])
            rec["status"] = why
            status[why] += 1
            ledger.write(canonical(rec) + "\n")
            if rank % 10000 == 0:
                db.commit()
                print(f"Read {rank:,} distinct training rows", flush=True)
            if rank == COUNT:
                break
    assert len(seen) == sum(status.values()) == COUNT
    assert tally["release_rows_read"] == COUNT + tally["tune_source_exclusions"] + tally["duplicate_full_rows"]
    db.commit()
    return dict(counts=dict(tally), selected_rows=COUNT, distinct_source_families=len(families),
                outcomes=dict(status), first_ink_errors=dict(errors), sample_pngs=sample_hashes,
                ordered_row_digest=selected_hash.hexdigest())


def action_json(action, words):
    result = []
    for i in unpack(action):
        if i > 0:
            result.append(words.hashes[i].hex())
        elif i == 0:
            result.append(None)
        else:
            gap, n = divmod(-i-1, 4)
            result.append(dict(offset=-gap if gap else "bos", width=n+1))
    return result


def freeze_model(tmp, db, words):
    rows, needed, counts = [], set(), Counter()
    q = db.execute("SELECT k,family,literal,bound,sample FROM votes ORDER BY k,family")
    for key, group in groupby(q, key=lambda row: row[0]):
        families, support, examples = set(), defaultdict(set), {}
        for _, fam, lit, bound, sample in group:
            families.add(fam)
            support[lit].add(fam)
            if bound:
                support[bound].add(fam)
                original = examples.setdefault(bound, sample)
                if original != sample:
                    examples[bound] = None
        counts["keys_observed"] += 1
        denom = len(families)
        for action, voters in support.items():
            bound = action in examples
            arm = "bound" if bound else "literal"
            counts[arm + "_observed"] += 1
            if len(voters) < 2 or 4*len(voters) < denom or (bound and examples[action] is not None):
                continue
            l, n, *full = unpack(key)
            optical_key = [[words.hashes[i].hex() for i in part]
                           for part in (full[:l], full[l:l+n], full[l+n:])]
            rows.append([optical_key, action_json(action, words), len(voters), denom])
            needed.update(i for i in unpack(action) if i > 0)
            counts[arm + "_admitted"] += 1
    rows.sort(key=lambda r: canonical(r[:2]))
    with ZipFile(tmp / "operations.zip", "w") as model:
        member(model, "operations.json", canonical(dict(schema=1, rules=rows)).encode(), compress=True)
        for i in sorted(needed, key=lambda i: words.hashes[i]):
            ink = word(words.names[i])
            assert sha256(ink).digest() == words.hashes[i]
            member(model, "ink/"+words.hashes[i].hex(), ink, compress=True)
    return dict(**counts, stored_literal_word_images=len(needed))


def verify_copy(tmp, db, words):
    literal = ClauseSplitter(tmp, "literal")
    referent = ClauseSplitter(tmp, "referent")
    with ZipFile(tmp / "copy_probe.zip", "w") as z:
        for tried, (rank, packed) in enumerate(db.execute("SELECT rank,src FROM probe ORDER BY rank"), 1):
            src = words.ink(unpack(packed))
            result, d = referent.answer(picture(src))
            if not d.get("copy_span"):
                continue
            a, b = d["copy_span"]
            target = d["copy_target"]
            assert result[1][target:target+b-a] == src[a:b]
            for idx in range(a, b):
                replacement = next((w for w in src if len(w) >= 2*CELL**2 and w != src[idx]), None)
                if replacement is None:
                    continue
                changed = src.copy()
                changed[idx] = replacement
                new, nd = referent.answer(picture(changed))
                if (nd.get("operation") != d["operation"] or nd.get("splice") != d["splice"]
                        or nd.get("copy_span") != [a,b]):
                    continue
                expected = list(result[1])
                expected[target+idx-a] = replacement
                assert new[1] == expected and new[1] != result[1]
                old_literal, ld = literal.answer(picture(src))
                new_literal, nld = literal.answer(picture(changed))
                assert not ld.get("copy_span") and not nld.get("copy_span")
                return dict(training_rank=rank, tried=tried, changed_source_index=idx,
                            original_ink=sha256(src[idx]).hexdigest(), changed_ink=sha256(replacement).hexdigest(),
                            original_decision=d, changed_decision=nd, literal_decisions=[ld,nld],
                            pngs=dict(original=preview(z,"referent/original",src,result),
                                      changed=preview(z,"referent/changed",changed,new),
                                      literal_original=preview(z,"literal/original",src,old_literal),
                                      literal_changed=preview(z,"literal/changed",changed,new_literal)))
    raise RuntimeError("No counterfactual binding witness for the frozen rules")


def run(tmp):
    start = time.monotonic()
    files = [Path(__file__).resolve(), ROOT/"ilm/visual_lm/clause_split.py", RANKING, PROTOCOL,
             ROOT/"scripts/natural_reason_data.py", ROOT/"ilm/visual_lm/natural_reason.py",
             ROOT/"ilm/visual_lm/optical_rewrite.py", ROOT/"scripts/etym/dictionary_parts.py",
             ROOT/"scripts/etym/dictionary_stream.py"]
    bindings = {str(p.relative_to(ROOT)): digest(p) for p in files}
    registration = WORK / "registration.json"
    if registration.exists():
        assert json.loads(registration.read_bytes()) == bindings
    else:
        (tmp / "registration.json").write_text(json.dumps(bindings, indent=2) + "\n")
        (tmp / "registration.json").replace(registration)
    pinned = {n: pin(DATA/n) for n in BLOBS}
    excluded, tune = exclusions()
    assert tune["rows"] == 5000
    words = Words()
    db = sqlite3.connect(tmp / "counts.sqlite")
    try:
        setup(db)
        data = collect(tmp, db, excluded, words)
        model = freeze_model(tmp, db, words)
        probe = verify_copy(tmp, db, words)
    finally:
        db.close()
    with gzip.open(tmp/"word_hashes.jsonl.gz", "wt") as f:
        for h in words.hashes[1:]:
            f.write(h.hex()+"\n")
    private = {n: digest(tmp/n) for n in ("rows.jsonl.gz","counts.sqlite","word_hashes.jsonl.gz",
                                          "roundtrips.zip","copy_probe.zip")}
    assert all(digest(ROOT / name) == h for name,h in bindings.items())
    rec = dict(upstream=UPSTREAM, upstream_git_blobs=BLOBS, upstream_sha256=pinned, tune_source_only=tune,
               training=data, operations=model, weights=digest(tmp/"operations.zip"), copy_probe=probe,
               private_training_files=private, distinct_rendered_spellings=len(words.ids),
               distinct_optical_words=len(words.by_hash), unsupported_spellings_encountered=len(words.failures),
               bindings=bindings, registration=digest(registration), primary_font=digest(FONTS[0]),
               elapsed_seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               memory_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0], cpu_affinity_count=len(os.sched_getaffinity(0)))
    (tmp/"fit.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2)+"\n")
    for n in private:
        (tmp/n).replace(WORK/n)
    (tmp/"operations.zip").replace(MODEL/"operations.zip")
    (tmp/"fit.json").replace(FIT)
    print(json.dumps(dict(outcomes=data["outcomes"], operations=model, probe_rank=probe["training_rank"],
                          peak_rss_kib=rec["peak_rss_kib"], seconds=rec["elapsed_seconds"])),flush=True)


if __name__ == "__main__":
    for p in (MODEL, WORK, FIT.parent):
        p.mkdir(parents=True, exist_ok=True)
    lock = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if FIT.exists():
            raise FileExistsError("The frozen fit already exists")
        with TemporaryDirectory(dir=WORK) as stage:
            run(Path(stage))
    finally:
        os.close(lock)
