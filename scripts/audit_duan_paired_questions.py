"""Census authentic training questions with two distinguishable Kangxi line answers."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from scripts import write_historical_passage as cli
from scripts.etym import duan_historical_evidence as hist, duan_passage_lines as lines
from scripts.etym import prepare_duan_commentary as data, qualify_duan_kangxi as source
from scripts.write_duan_glyph import png

PUBLIC = data.ROOT / "references/evidence/duan_paired_questions"
REG = data.ROOT / "references/duan_paired_question_feasibility_protocol.md"
LIMITS = {"strong_pair": 40, "shorter_pair_only": 40, "structural_without_pair": 16}
SALT = "kangxi-two-requests-train-v1|"


def digest(raw):
    return sha256(raw).hexdigest()


def seqhash(seq):
    return digest("\n".join(seq).encode("ascii"))


def windows(pieces, k):
    return {text[i : i + k] for _, text in pieces for i in range(len(text) - k + 1)}


def assess_head(head, links, ev):
    units, runs, records, omitted = lines.lookup(ev, head)
    im = cli.pack(units, ev.palette)
    native, _ = cli.unpack(im)
    if native != units:
        raise ValueError("Source page does not roundtrip")
    png_hash = digest(png(im))
    qrows = []
    for r in links:
        for text, seq in ((r["text"], r["note_keys"]), (r["lemma"], r["lemma_keys"])):
            for c, k in zip(text, seq, strict=True):
                if c in ev.keys and ev.keys[c] != k:
                    raise ValueError(
                        "Shared written graph differs in the two pictured editions"
                    )
        note = source.runs(r["text"])
        lemma = source.runs(r["lemma"])
        eligible = any(len(t) >= 2 for _, t in note)
        note5 = windows(note, 5) - {
            r["lemma"][i : i + 5] for i in range(len(r["lemma"]) - 4)
        }
        short = windows(note, 3) | windows(lemma, 3)
        qrows.append(
            dict(
                id=r["id"],
                entry_id=r["id"].rsplit("/note/", 1)[0],
                clause=r["index"],
                lemma=r["lemma"],
                note=r["text"],
                eligible=eligible,
                lemma_sha256=seqhash(r["lemma_keys"]),
                native_matches=[[], []],
            )
        )
        q = qrows[-1]
        if not eligible:
            continue
        for j, (line, pieces) in enumerate(zip(records, runs, strict=True)):
            words = [(i, line["text"][i : i + len(s)]) for i, s in pieces]
            a, b = sorted(note5 & windows(words, 5)), sorted(short & windows(words, 3))
            if a:
                q["native_matches"][0].append([j, a[0]])
            if b:
                q["native_matches"][1].append([j, b[0]])
    page_lines = [
        dict(
            address=f"{r['file']}:{r['line']}:{r['start']}-{r['end']}",
            text=r["text"],
            sequence_sha256=seqhash(r["keys"]),
        )
        for r in records
    ]
    q_by_entry = defaultdict(set)
    elig_by_entry = defaultdict(set)
    assignments = [set(), set()]
    for q in qrows:
        q_by_entry[q["entry_id"]].add(q["lemma_sha256"])
        if q["eligible"]:
            elig_by_entry[q["entry_id"]].add(q["lemma_sha256"])
    for x, y in combinations(qrows, 2):
        if x["entry_id"] != y["entry_id"] or x["lemma_sha256"] == y["lemma_sha256"]:
            continue
        # Unique physical assignment, independent of duplicated attached notes or edition lines.
        a, b = sorted((x, y), key=lambda q: q["lemma_sha256"])
        for k in range(2):
            for i, _ in a["native_matches"][k]:
                for j, _ in b["native_matches"][k]:
                    p, d = [page_lines[v]["sequence_sha256"] for v in (i, j)]
                    if p != d:
                        assignments[k].add(
                            (a["entry_id"], a["lemma_sha256"], b["lemma_sha256"], p, d)
                        )
    if not assignments[0] <= assignments[1]:
        raise ValueError("Every long assignment should also match short windows")
    if max(map(len, q_by_entry.values())) < 2:
        stage = "insufficient_linked_questions"
    elif max(map(len, elig_by_entry.values()), default=0) < 2:
        stage = "insufficient_eligible_questions"
    elif len({u.keys for u in units}) < 2:
        stage = "insufficient_distinct_lines"
    else:
        stage = (
            "strong_pair"
            if assignments[0]
            else "shorter_pair_only"
            if assignments[1]
            else "structural_without_pair"
        )
    return dict(
        head=head,
        stage=stage,
        page_png_sha256=png_hash,
        lines=page_lines,
        questions=qrows,
        omitted=omitted,
        assignment_counts=list(map(len, assignments)),
    )


def census(dst):
    pins = {
        REG: "4e42717bd0e419b2d52a18885e4606c58e2157b5f9945a3e1e46b30c8ac34ca0",
        hist.PUBLIC
        / "result.json": "d00de3d9987da2c5b75306092c18fa4161c238056490f66432ba2a5e60fa8e57",
        hist.PUBLIC
        / "coverage.json": "eb93e99f290b606dd3cfbbf6c1f239b5e2930f032f73745e4bb5a895af6cfaa4",
    }
    pins.update(
        {
            data.ROOT / k: v
            for k, v in json.loads((hist.PUBLIC / "coverage.json").read_bytes())[
                "bindings"
            ].items()
        }
    )
    for p, pin in pins.items():
        if data.hashfile(p) != pin:
            raise ValueError(f"Changed source {p}")
    links, _ = source.training()
    byhead = defaultdict(list)
    for link in links:
        byhead[link["head"]].append(link)
    ev = hist.Evidence(byhead)
    heads = [assess_head(head, qs, ev) for head, qs in byhead.items()]
    panel = []
    for stage, n in LIMITS.items():
        available = (r for r in heads if r["stage"] == stage)
        panel.extend(
            sorted(available, key=lambda r: digest((SALT + r["head"]).encode()))[:n]
        )
    # The panel includes full transcriptions of the note links and candidate lines.
    # The all-head ledger keeps reconstructible addresses, hashes and individual hits.
    (dst / "panel.json").write_bytes(data.line(panel))
    for r in heads:
        for q in r["questions"]:
            q.pop("lemma")
            q.pop("note")
        for line in r["lines"]:
            line.pop("text")
    data.write_gzip(dst / "heads.jsonl.gz", map(data.line, heads))
    stages = Counter(r["stage"] for r in heads)
    bindings = {str(p.relative_to(data.ROOT)): h for p, h in pins.items()}
    for p in (Path(__file__), Path(lines.__file__), Path(cli.__file__)):
        bindings[str(p.relative_to(data.ROOT))] = data.hashfile(p)
    receipt = dict(
        bindings=bindings,
        links=len(links),
        heads=len(heads),
        stages=stages,
        assignments=[sum(r["assignment_counts"][k] for r in heads) for k in range(2)],
        selected=Counter(r["stage"] for r in panel),
        files={n: data.hashfile(dst / n) for n in ("heads.jsonl.gz", "panel.json")},
    )
    (dst / "census.json").write_bytes(data.line(receipt))
    print(
        {k: receipt[k] for k in ("links", "heads", "stages", "assignments", "selected")}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PUBLIC)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Assign one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        census(stage)
        stage.rename(args.out)
