"""Authenticate the independent ballot and replay archived pixels before joining votes."""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ilm.visual_lm.discourse_actions import BREAK, STOP, WordImages
from ilm.visual_lm.grounded_ink import render_answer
from scripts.evaluate_visual_clause_split import (
    check,
    digest,
    file_hash,
    load,
    picture,
    raster,
    read_runs,
    tokens,
    write_json,
)
from scripts.freeze_fresh_discourse_origins import PAIRED, PINS
from scripts.natural_reason_data import QUESTION, glyph, page
from scripts.prepare_fresh_discourse_origins import OUT, ROOT, WORK
from scripts.release_discourse_twins import pixel_id
from scripts.test_discourse_terminal_ink import encoded, endings

FREEZE_COMMIT = "4e27a5e8f543aa79d807fe06fb8692169df8aea8"
ARMS = ("reader", "native", "detached")
VOTES = ("naming_fact", "two_grammatical", "unsupported")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def committed(commit, path):
    return git("show", f"{commit}:{path.relative_to(ROOT)}")


def ballots_by_id(ballot, records):
    rows = ballot["ballots"]
    by_id = {r["id"]: r for r in rows}
    require(
        len(by_id) == len(rows) and set(by_id) == set(records),
        "Missing, duplicate or extra votes",
    )
    for r in rows:
        require(
            all(isinstance(r[v], bool) for v in VOTES)
            and isinstance(r["reason"], str)
            and r["reason"].strip(),
            "Expected three binary votes and a rationale",
        )
    return by_id


def png(z, member):
    blob = z.read(member)
    require(member == digest(blob) + ".png", "PNG address disagrees with bytes")
    return blob


def replay_trace(index, supplied, trace):
    words = [w for line in read_runs(raster(supplied)) for w in line]
    ids = [index.read_word(w) for w in words]
    actions = trace["trace"]
    require(len(actions) == trace["steps"] == len(trace["logp"]) <= 100, "Action count")
    if not words:
        require(
            not actions and not trace["stopped"], "Empty selection generated actions"
        )
        return []
    require(
        bool(actions) and (trace["stopped"] or len(actions) == 100),
        "Unexpected termination",
    )
    require(
        trace["stopped"] == (actions[-1] == STOP) and STOP not in actions[:-1],
        "STOP mismatch",
    )
    reachable = set(index.bank_routes)
    for w in ids:
        reachable.update(index.variants(w))
    groups = [[]]
    for a in actions:
        if a == BREAK:
            groups.append([])
        elif a != STOP:
            require(a in reachable, "Motor address unavailable on this source")
            groups[-1].append(index.word_ink(a))
    return groups


def recount(records, named, sources, review, inputs, votes):
    marks = tuple(glyph(c) for c in ".?!")
    index = WordImages.from_motors(PAIRED / "motors.zip")
    rows, triples, cases = [], {}, defaultdict(dict)
    expected = [(s["row"], arm) for s in sources for arm in ARMS]
    require(
        [(r["row"], r["arm"]) for r in named] == expected,
        "Arm ledger order or completeness",
    )
    by_row = {s["row"]: s for s in sources}
    for r in named:
        s, record = by_row[r["row"]], records[r["id"]]
        require(s["family"] == r["family"], "Family mismatch")
        require(
            all(
                r[k] == record[k if k != "source" else "page"]
                for k in ("source", "question", "answer")
            ),
            "Arm/packet address mismatch",
        )
        src, q, ans = (
            png(review, r[name]) for name in ("source", "question", "answer")
        )
        require(
            src == encoded(page(s)) and q == encoded(picture(tokens(QUESTION))),
            "Unbound source or question",
        )
        key = tuple(pixel_id(b) for b in (src, q, ans))
        require(
            triples.setdefault(key, r["id"]) == r["id"], "Uncollapsed pixel duplicate"
        )
        lo, hi = r["reader_span_inclusive"]
        body = [w for line in read_runs(raster(src))[1:] for w in line]
        require(0 <= lo <= hi < len(body), "Invalid passage addresses")
        selected = tuple(body[lo : hi + 1])
        if r["arm"] == "reader":
            require(
                r["trace"] is None and r["supplied"] is None,
                "Reader has writer actions",
            )
            groups, stopped = [selected], None
        else:
            require(
                cases[r["row"]]["reader"]["span"] == [lo, hi],
                "Writers received different spans",
            )
            supplied = png(inputs, r["supplied"])
            expected_source = endings(selected, marks)[r["arm"]]
            require(
                supplied == encoded(picture(expected_source)),
                "Input pixels differ from registered treatment",
            )
            groups = replay_trace(index, supplied, r["trace"])
            stopped = r["trace"]["stopped"]
        require(list(map(len, groups)) == r["group_lengths"], "Group length mismatch")
        require(
            ans == encoded(render_answer(groups)),
            "Archived answer does not replay from source/actions",
        )
        require(
            pixel_id(ans)
            == pixel_id(
                encoded(render_answer([tokens(t) for t in record["answer_reading"]]))
            ),
            "Optical answer differs from native pixels",
        )
        v = votes[r["id"]]
        content = v["naming_fact"] and v["two_grammatical"] and not v["unsupported"]
        structured = (
            None
            if stopped is None
            else bool(stopped and len(groups) == 2 and all(groups))
        )
        result = dict(
            row=r["row"],
            family=r["family"],
            arm=r["arm"],
            id=r["id"],
            span=[lo, hi],
            **{k: v[k] for k in VOTES},
            content=content,
            stopped=stopped,
            structured=structured,
            strict=None if structured is None else structured and content,
        )
        rows.append(result)
        cases[r["row"]][r["arm"]] = result
    require(
        len(triples) == len(records) and {r["id"] for r in named} == set(records),
        "Packet coverage",
    )
    return rows, cases


def summarize(cases):
    counts, comparisons = {}, {}
    for arm in ARMS:
        measures = (
            (*VOTES, "content")
            if arm == "reader"
            else (*VOTES, "content", "structured", "stopped", "strict")
        )
        counts[arm] = {
            m: sum(page[arm][m] for page in cases.values()) for m in measures
        }
    for old, new in (
        ("native", "detached"),
        ("reader", "detached"),
        ("reader", "native"),
    ):
        moves = {}
        for m in counts[old].keys() & counts[new].keys():
            pairs = Counter((p[old][m], p[new][m]) for p in cases.values())
            moves[m] = dict(
                gained=pairs[False, True],
                lost=pairs[True, False],
                both=pairs[True, True],
                neither=pairs[False, False],
            )
        comparisons[f"{old}_to_{new}"] = {k: moves[k] for k in sorted(moves)}
    passes = dict(
        full_panel=len(cases) == 24,
        strict_at_least_12=counts["detached"]["strict"] >= 12,
        naming_at_least_20=counts["detached"]["naming_fact"] >= 20,
        strict_above_native=counts["detached"]["strict"] > counts["native"]["strict"],
    )
    return dict(
        pages=len(cases),
        counts=counts,
        paired=comparisons,
        criteria=passes,
        advances=all(passes.values()),
    )


def score(ballot_commit, dest):
    seal = git("rev-parse", "--verify", ballot_commit + "^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", FREEZE_COMMIT, seal)
    path = OUT / "ballot.json"
    require(committed(seal, path) == path.read_bytes(), "Ballot changed since seal")
    for p, sha in PINS.items():
        check(p, sha)
    require(
        (OUT / "freeze.json").read_bytes()
        == committed(FREEZE_COMMIT, OUT / "freeze.json"),
        "Changed freeze",
    )
    freeze = load(OUT / "freeze.json")
    paths = {}
    for name, sha in freeze["files"].items():
        p = OUT / name if (OUT / name).exists() else WORK / name
        check(p, sha)
        paths[name] = p
    ballot, packet, mapping = (
        load(p) for p in (path, paths["packet.json"], paths["mapping.json"])
    )
    require(
        ballot["packet_sha256"]
        == mapping["packet_sha256"]
        == file_hash(paths["packet.json"]),
        "Bad packet join",
    )
    require(
        packet["review_zip"] == file_hash(paths["review.zip"]), "Review archive changed"
    )
    require(
        mapping["inputs_sha256"] == file_hash(paths["writer_inputs.zip"])
        and mapping["roster_sha256"] == file_hash(OUT / "sources.json"),
        "Wrong mapping dependencies",
    )
    records = {r["id"]: r for r in packet["records"]}
    require(len(records) == len(packet["records"]), "Duplicate opaque labels")
    votes = ballots_by_id(ballot, records)
    with ZipFile(paths["review.zip"]) as review, ZipFile(
        paths["writer_inputs.zip"]
    ) as inputs:
        rows, cases = recount(
            records,
            mapping["ledger"],
            load(OUT / "sources.json")["sources"],
            review,
            inputs,
            votes,
        )
    receipt = dict(
        **summarize(cases),
        replayed=len(rows),
        unique_ballots=len(votes),
        freeze_commit=FREEZE_COMMIT,
        ballot_commit=seal,
        ballot_sha256=file_hash(path),
        freeze_sha256=file_hash(OUT / "freeze.json"),
        files=freeze["files"],
        rows=rows,
    )
    write_json(dest / "result.json", receipt)
    for f in ("writer_inputs.zip", "mapping.json"):
        if not (OUT / f).exists():
            shutil.copyfile(paths[f], dest / f)
            (dest / f).replace(OUT / f)
    (dest / "result.json").replace(OUT / "result.json")
    print(receipt["counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ballot_commit")
    args = p.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU core")
    with TemporaryDirectory(dir=OUT) as tmp:
        score(args.ballot_commit, Path(tmp))
