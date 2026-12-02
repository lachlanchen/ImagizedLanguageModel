"""Locate attested revisions of the same training source in WikiSplit and DiscoFuse."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
import unicodedata
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/authored_split_pairs"
WORK = ROOT / "artifacts/authored_split_pairs"
DATA = ROOT / "artifacts/discofuse_paired_writer/data"
MANIFEST = "4af455aa29be725cda15a50f562933c2d23c96685b4ad4b527f9b763dba8c9bf"
WIKI = ROOT / "data/wiki_split_source/train.tsv.zip"
DISCO = ROOT / "data/discofuse/wikipedia.zip"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key(s):
    return sha256(
        " ".join(unicodedata.normalize("NFKC", s).casefold().split()).encode()
    ).digest()


def main():
    import fcntl
    from scripts.natural_reason_data import runs

    WORK.mkdir(exist_ok=True)
    PUBLIC.mkdir(exist_ok=True)
    out = PUBLIC / "result.json"
    start = monotonic()
    loc = DATA / "train.locators.jsonl.gz"
    with (WORK / "lock").open("a") as lock, TemporaryDirectory(dir=WORK) as td:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        m = json.loads((DATA / "manifest.json").read_bytes())
        ws_hash = json.loads(
            (ROOT / "references/evidence/visual_clause_split/fit.json").read_bytes()
        )["upstream_sha256"]["train.tsv.zip"]
        if (
            digest(DATA / "manifest.json") != MANIFEST
            or digest(loc) != m["files"][loc.name]
            or digest(WIKI) != ws_hash
            or digest(DISCO) != m["archive_sha256"]
        ):
            raise ValueError("Source archives do not match original training release")
        families = {}
        with gzip.open(loc, "rt") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                if r[0] != i:
                    raise ValueError("Unordered training family")
                if not 32768 <= i < 33024:
                    families[bytes.fromhex(r[5])] = i
        if len(families) != 1000000 - 256:
            raise ValueError("Unexpected source population")
        candidates = defaultdict(list)
        counts = Counter()
        with ZipFile(WIKI) as z, z.open("train.tsv") as f:
            offset = 0
            for n, row in enumerate(f, 1):
                here = offset
                offset += len(row)
                counts["wiki_rows"] += 1
                src, sep, target = row.rstrip(b"\r\n").partition(b"\t")
                if not sep:
                    raise ValueError(f"Malformed WikiSplit row {n}")
                src = src.decode()
                idx = families.get(key(src))
                if idx is None:
                    continue
                counts["matching_rows"] += 1
                target = target.decode().split("<::::>")
                if len(target) != 2 or not all(t.strip() for t in target):
                    counts["bad_split"] += 1
                    continue
                candidates[idx].append(
                    (src, target, n, here, len(row), sha256(row).hexdigest())
                )
        del families
        distinct = defaultdict(set)
        sealed = []
        with gzip.open(loc, "rt") as f, ZipFile(DISCO) as z, z.open(
            "discofuse_v1/wikipedia/train.tsv"
        ) as natural:
            for line in f:
                if not candidates:
                    break
                r = json.loads(line)
                i = r[0]
                if i not in candidates:
                    continue
                natural.seek(r[2])
                b = natural.read(r[3])
                if sha256(b).hexdigest() != r[4]:
                    raise ValueError("DiscoFuse training offset changed")
                src, second, *fields = b.decode().rstrip("\r\n").split("\t")
                if second.strip():
                    raise ValueError("Expected one source sentence")
                original = [x.split() for x in fields[:2]]
                seen = set()
                for s, gs, n, off, length, h in candidates.pop(i):
                    if key(s) != key(src):
                        raise ValueError("Normalized source mismatch")
                    words = [g.split() for g in gs]
                    alt = tuple(tuple(g) for g in words)
                    if alt in seen:
                        continue
                    seen.add(alt)
                    same_string = s == src
                    same_ink = s.split() == src.split() or runs(s) == runs(src)
                    different = words != original and [runs(g) for g in gs] != [
                        runs(x) for x in fields[:2]
                    ]
                    for cond, name in (
                        (True, "normalized"),
                        (same_string, "exact_string"),
                        (same_ink, "same_ink"),
                        (same_ink and different, "same_ink_different_answer"),
                    ):
                        if cond:
                            distinct[name].add(i)
                    sealed.append(
                        dict(
                            family=i,
                            disco_offset=r[2],
                            disco_bytes=r[3],
                            disco_sha256=r[4],
                            wiki_line=n,
                            wiki_offset=off,
                            wiki_bytes=length,
                            wiki_sha256=h,
                            original=src,
                            automatic=fields[:2],
                            revision_input=s,
                            revision=gs,
                            same_string=same_string,
                            same_ink=same_ink,
                            different_answer=different,
                        )
                    )
        if candidates:
            raise ValueError("Unresolved candidate locators")
        tmp = Path(td) / "pairs.jsonl"
        with tmp.open("w") as f:
            for r in sealed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        elapsed = monotonic() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if rss >= 2 * 2**30 or elapsed > 300:
            raise RuntimeError("Registered resource ceiling exceeded")
        summary = {
            k: len(distinct[k])
            for k in (
                "normalized",
                "exact_string",
                "same_ink",
                "same_ink_different_answer",
            )
        }
        info = dict(
            disco_families=999744,
            excluded=256,
            rows=dict(counts),
            distinct_families=summary,
            alternative_rows=len(sealed),
            review_threshold_passed=summary["same_ink_different_answer"] >= 256,
            seconds=elapsed,
            max_rss=rss,
            local_manifest_sha256=digest(tmp),
            code=digest(Path(__file__)),
            registration=digest(ROOT / "references/authored_split_pairs_protocol.md"),
            inputs={
                WIKI.name: ws_hash,
                DISCO.name: m["archive_sha256"],
                loc.name: m["files"][loc.name],
            },
        )
        (Path(td) / "result.json").write_text(json.dumps(info, indent=2) + "\n")
        tmp.replace(WORK / "pairs.jsonl")
        (Path(td) / "result.json").replace(out)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.nice(10)
    signal.alarm(300)
    main()
