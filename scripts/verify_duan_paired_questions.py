"""Recount the registered TRAIN screen and export the native evidence for confirmed pairs."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import resource
from zipfile import ZipFile, ZipInfo
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from PIL import Image
from scripts import write_historical_passage as cli
from scripts.audit_duan_paired_questions import PUBLIC, LIMITS, SALT, seqhash
from scripts.etym import duan_historical_evidence as hist, duan_passage_lines as lines
from scripts.etym import qualify_duan_kangxi as src, prepare_duan_commentary as data
from scripts.write_duan_glyph import png


def recount(r):
    # Collapse duplicate note links/line pictures before counting distinct matchings.
    byentry = defaultdict(dict)
    for q in r["questions"]:
        bylemma = byentry[q["entry_id"]]
        obj = bylemma.setdefault(q["lemma_sha256"], [False, set(), set()])
        obj[0] |= q["eligible"]
        for k, hits in enumerate(q["native_matches"], 1):
            obj[k].update(r["lines"][idx]["sequence_sha256"] for idx, _ in hits)
    counts = [0, 0]
    for bylemma in byentry.values():
        for a, b in combinations(bylemma.values(), 2):
            for k in (1, 2):
                counts[k - 1] += len(a[k]) * len(b[k]) - len(a[k] & b[k])
    if max(map(len, byentry.values())) < 2:
        stage = "insufficient_linked_questions"
    elif not any(sum(q[0] for q in value.values()) >= 2 for value in byentry.values()):
        stage = "insufficient_eligible_questions"
    elif len({line["sequence_sha256"] for line in r["lines"]}) < 2:
        stage = "insufficient_distinct_lines"
    else:
        stage = (
            "strong_pair"
            if counts[0]
            else "shorter_pair_only"
            if counts[1]
            else "structural_without_pair"
        )
    return stage, counts


def verify(dst):
    cov = json.loads((PUBLIC / "census.json").read_bytes())
    for filename, h in cov["bindings"].items():
        if data.hashfile(data.ROOT / filename) != h:
            raise ValueError(f"Changed bound source {filename}")
    for filename, h in cov["files"].items():
        if data.hashfile(PUBLIC / filename) != h:
            raise ValueError(f"Changed ledger or panel {filename}")
    with gzip.open(PUBLIC / "heads.jsonl.gz", "rb") as f:
        ledger = list(map(json.loads, f))
    panel = json.loads((PUBLIC / "panel.json").read_bytes())
    reading = json.loads((PUBLIC / "reading.json").read_bytes())
    if (
        len({r["head"] for r in ledger}) != 4018
        or sum(len(r["questions"]) for r in ledger) != 9710
    ):
        raise ValueError("Incomplete all-head ledger")
    for r in ledger:
        if recount(r) != (r["stage"], r["assignment_counts"]):
            raise ValueError("Distinct matching recount differs")
    totals = [sum(r["assignment_counts"][k] for r in ledger) for k in range(2)]
    if (
        dict(Counter(r["stage"] for r in ledger)) != cov["stages"]
        or totals != cov["assignments"]
    ):
        raise ValueError("Census summary differs")
    expected = [
        r["head"]
        for stage, n in LIMITS.items()
        for r in sorted(
            (r for r in ledger if r["stage"] == stage),
            key=lambda r: sha256((SALT + r["head"]).encode()).digest(),
        )[:n]
    ]
    if expected != [r["head"] for r in panel] or expected != [
        r["head"] for r in reading
    ]:
        raise ValueError("Reservation/reading order differs")
    attested = {r["id"]: r for r in src.training()[0]}
    bank = data.load_palette()
    ev = hist.Evidence(expected)
    summary = defaultdict(Counter)
    export = 0
    with ZipFile(dst / "confirmed.zip", "w") as z:
        for r, v in zip(panel, reading, strict=True):
            h = r["head"]
            us, _, rs, _ = lines.lookup(ev, h)
            raw = png(cli.pack(us, ev.palette))
            if (
                sha256(raw).hexdigest() != r["page_png_sha256"]
                or r["page_png_sha256"] != v["page_png_sha256"]
                or v["stage"] != r["stage"]
            ):
                raise ValueError("Wrong common page or stratum")
            for q in r["questions"]:
                link = attested[q["id"]]
                if (
                    link["head"] != h
                    or link["index"] != q["clause"]
                    or link["lemma"] != q["lemma"]
                    or link["text"] != q["note"]
                    or seqhash(link["lemma_keys"]) != q["lemma_sha256"]
                ):
                    raise ValueError(
                        "Review question differs from native training link"
                    )
            for line, s in zip(rs, r["lines"], strict=True):
                if (
                    s["text"] != line["text"]
                    or s["sequence_sha256"] != seqhash(line["keys"])
                    or s["address"]
                    != f"{line['file']}:{line['line']}:{line['start']}-{line['end']}"
                ):
                    raise ValueError("Reviewed line differs from edition")
            if (
                v["judgment"] not in ("unconfirmed", "confirmed", "indeterminate")
                or not v["reason"]
            ):
                raise ValueError("Invalid judgment")
            summary[r["stage"]][v["judgment"]] += 1
            if v["judgment"] != "confirmed":
                if v["pair"] is not None:
                    raise ValueError("Unexpected confirmed pair")
                continue
            pair = v["pair"]
            if len(pair) != 2:
                raise ValueError("Two questions required")
            folder = str(export + 1).zfill(2) + "-" + h + "/"
            items = {"page.png": raw}
            qseq = []
            aseq = []
            entries = []
            for j, s in enumerate(pair, 1):
                q = next(q for q in r["questions"] if q["id"] == s["note_id"])
                idx = s["line_index"]
                if (
                    not q["eligible"]
                    or q["lemma"] != s["question"]
                    or r["lines"][idx]["address"] != s["passage"]
                ):
                    raise ValueError("Wrong chosen question or answer interval")
                link = attested[q["id"]]
                qseq.append(link["lemma_keys"])
                entries.append(q["entry_id"])
                aseq.append(us[idx].keys)
                for name, seq, ink in (
                    ("question", qseq[-1], bank),
                    ("note", link["note_keys"], bank),
                    ("passage", aseq[-1], ev.palette),
                ):
                    rawline = png(hist.duan_page.pack_note(seq, ink))
                    with Image.open(BytesIO(rawline)) as img:
                        if hist.duan_page.read_note(img)[0] != seq:
                            raise ValueError("Native line replay failed")
                    items[f"{name}_{j}.png"] = rawline
            if qseq[0] == qseq[1] or aseq[0] == aseq[1] or entries[0] != entries[1]:
                raise ValueError(
                    "Failed question/passage distinctness or entry identity"
                )
            items["provenance.json"] = data.line(
                v | {"images": {n: sha256(b).hexdigest() for n, b in items.items()}}
            )
            for name, b in items.items():
                z.writestr(ZipInfo(folder + name), b)
            export += 1
    verdict = dict(
        heads=len(ledger),
        all_links=sum(len(r["questions"]) for r in ledger),
        independently_recounted_assignments=totals,
        verified_panel=len(panel),
        confirmed=export,
        by_stratum=summary,
        required=24,
        proceed=export >= 24,
        reviewed_heads=[v["head"] for v in reading if v["judgment"] == "confirmed"],
        files={
            n: data.hashfile(PUBLIC / n)
            for n in ["census.json", "heads.jsonl.gz", "panel.json", "reading.json"]
        },
        specimens_sha256=data.hashfile(dst / "confirmed.zip"),
        verifier_sha256=data.hashfile(Path(__file__)),
        reviewer="One model reader who implemented the preceding intact-line writer; source-aware, unblinded.",
    )
    (dst / "result.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Assign one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        dst = Path(tmp)
        verify(dst)
        for name in ("confirmed.zip", "result.json"):
            dest = PUBLIC / name
            if dest.exists() and data.hashfile(dest) != data.hashfile(dst / name):
                raise ValueError(f"Existing result differs: {name}")
        for name in ("confirmed.zip", "result.json"):
            (dst / name).replace(PUBLIC / name)
