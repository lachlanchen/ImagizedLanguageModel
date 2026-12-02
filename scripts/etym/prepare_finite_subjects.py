"""Prepare aligned subject and finite-predicate supervision from released English treebanks."""

from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.natural_reason_data import ROOT, word
from scripts.train_discourse_twins import digest, save_json, single_owner

WORK = ROOT / "artifacts/finite_subject_writer"
PUBLIC = ROOT / "references/evidence/finite_subject_writer"
PROTOCOL = ROOT / "references/finite_subject_writer_protocol.md"
RAW = ROOT / "data/raw/ud_english_roles_215"
PIN = ROOT / "references/evidence/natural_pictured_roles_v1/corpus.json"


def blocks(path):
    with path.open("rb") as stream:
        rows = []
        offset = 0
        for line in stream:
            if line.strip():
                rows.append(line)
                continue
            if rows:
                blob = b"".join(rows)
                yield offset, blob
                rows = []
            offset = stream.tell()
        if rows:
            yield offset, b"".join(rows)


def anchors(fields):
    if not 4 <= len(fields) <= 96:
        return "word_count"
    roots = [i for i, f in enumerate(fields) if f[6] == "0" and f[7] == "root"]
    if len(roots) != 1:
        return "root_count"
    root = roots[0]
    subject = [
        i
        for i, f in enumerate(fields)
        if f[6] == fields[root][0] and f[7] in ("nsubj", "nsubj:pass")
    ]
    if len(subject) != 1:
        return "subject_count"

    def finite(f):
        return f[3] in ("AUX", "VERB") and "VerbForm=Fin" in f[5].split("|")

    if finite(fields[root]):
        return subject[0], root
    for i, f in enumerate(fields):
        if (
            f[6] == fields[root][0]
            and f[7].split(":")[0] in ("aux", "cop")
            and finite(f)
        ):
            return subject[0], i
    return "finite_predicate"


def main():
    receipt = PUBLIC / "preparation.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    start = monotonic()
    pins = json.loads(PIN.read_bytes())["files"]
    forms, glyphs, word_ids = {}, {}, {}
    words = []
    counts = {}
    retained = set()
    locators = []
    rows = []
    aliases = Counter()
    for corpus in ("EWT", "GUM"):
        key = f"{corpus}/en_{corpus.lower()}-ud-train.conllu"
        src = RAW / key
        if digest(src) != pins[key]:
            raise ValueError("Changed training treebank")
        c = counts[corpus] = Counter()
        for offset, blob in blocks(src):
            c["considered"] += 1
            lines = blob.decode().splitlines()
            fields = [
                v for l in lines if len(v := l.split("\t")) == 10 and v[0].isdigit()
            ]
            found = anchors(fields)
            if isinstance(found, str):
                c[found] += 1
                continue
            sub, fin = found
            ids = []
            try:
                for f in fields:
                    spelling = f[1]
                    if spelling not in forms:
                        ink = word(spelling)
                        if not ink:
                            raise ValueError("no visible ink")
                        cells = tuple(
                            glyphs.setdefault(ink[i : i + 1024], len(glyphs))
                            for i in range(0, len(ink), 1024)
                        )
                        if cells not in word_ids:
                            word_ids[cells] = len(words)
                            words.append(cells)
                        else:
                            aliases["additional_spellings"] += 1
                        if len(cells) != len(spelling):
                            aliases["spellings_with_invisible_codepoints"] += 1
                        forms[spelling] = word_ids[cells]
                    ids.append(forms[spelling])
            except ValueError as err:
                if str(err) != "no visible ink" and "font" not in str(err):
                    raise
                c["unrenderable"] += 1
                continue
            source = tuple(ids)
            if source in retained:
                c["duplicate_ink"] += 1
                continue
            retained.add(source)
            if sub == fin:
                raise ValueError("Subject and predicate share a token")
            sid = next(
                l.split(" = ", 1)[1] for l in lines if l.startswith("# sent_id = ")
            )
            record = dict(
                corpus=corpus,
                sentence=sid,
                offset=offset,
                length=len(blob),
                sha256=sha256(blob).hexdigest(),
                subject=sub,
                finite=fin,
                words=len(fields),
            )
            locators.append(record)
            rows.append(
                dict(w=ids, upos=[f[3] for f in fields], subject=sub, finite=fin)
            )
            c["kept"] += 1
        if c["considered"] != sum(c.values()) - c["considered"]:
            raise ValueError("Unaudited source exclusion")
    encode = lambda x: json.dumps(x, separators=(",", ":")).encode()

    def jsonl(records):
        return b"".join(encode(r) + b"\n" for r in records)

    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td)
        palette = BytesIO()
        np.save(
            palette,
            np.frombuffer(b"".join(glyphs), dtype=np.uint8).reshape(-1, 32, 32),
            allow_pickle=False,
        )
        with ZipFile(
            stage / "pictured_training.zip", "w", compression=ZIP_DEFLATED
        ) as z:
            for n, v in (
                ("glyphs.npy", palette.getvalue()),
                ("words.jsonl", jsonl(words)),
                ("rows.jsonl", jsonl(rows)),
            ):
                z.writestr(ZipInfo(n), v, compress_type=ZIP_DEFLATED)
        with (stage / "training_locators.jsonl.gz").open("wb") as f, gzip.GzipFile(
            fileobj=f, filename="", mode="wb", mtime=0
        ) as out:
            out.write(jsonl(locators))
        total_words = sum(len(r["w"]) for r in rows)
        before = sum(r["subject"] < r["finite"] for r in rows)
        result = dict(
            train_sources=len(rows),
            words=total_words,
            subjects_before_finite=before,
            subjects_after_finite=len(rows) - before,
            forms=len(forms),
            distinct_word_ink=len(words),
            glyphs=len(glyphs),
            aliases=aliases,
            by_corpus=counts,
            upstream={n: h for n, h in pins.items() if n.endswith("-train.conllu")},
            protocol=digest(PROTOCOL),
            code=digest(Path(__file__)),
            native=digest(stage / "pictured_training.zip"),
            locators=digest(stage / "training_locators.jsonl.gz"),
            seconds=monotonic() - start,
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )
        if result["seconds"] > 600 or result["peak_rss"] >= 4 * 2**30:
            raise RuntimeError("Preparation exceeded registered resources")
        (stage / "pictured_training.zip").replace(WORK / "pictured_training.zip")
        PUBLIC.mkdir(exist_ok=True)
        (stage / "training_locators.jsonl.gz").replace(
            PUBLIC / "training_locators.jsonl.gz"
        )
        save_json(receipt, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    with single_owner(WORK / "lock"):
        main()
