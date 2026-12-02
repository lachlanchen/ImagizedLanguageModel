"""Run prepare, emit, then aggregate after both disjoint masked review files arrive."""

import argparse
from collections import Counter
from itertools import combinations
import fcntl
import gzip
import json
import os
from pathlib import Path
import resource
import signal
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = "1"

from scripts import prepare_attested_opening_pages as selector
from scripts.evaluate_visual_boundary_origins import answer_png, read_answer, check_page
from scripts.evaluate_visual_clause_split import (
    Pictures,
    Readback,
    check,
    digest,
    file_hash,
    load,
    raster,
    write_json,
)
from scripts.natural_reason_data import QUESTION, page, runs
from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.reason_passage import PassageReader
from ilm.visual_lm.attested_openings import OpeningWriter, CHECKPOINT

prior = selector.prior
require = selector.require
WORK = ROOT / "artifacts/standalone_etymology"
PUBLIC = ROOT / "references/evidence/standalone_etymology"
ARCHIVE = ROOT / "publication/ilm-nature/evidence/standalone_etymology.zip"
MODEL = ROOT / "models/attested_openings"
READER = ROOT / "models/visual_reason_passage/contextual.npz"
FIT = ROOT / "references/evidence/attested_openings/fit.json"
FIT_WORK = ROOT / "artifacts/attested_openings/fit"
PROTOCOL = ROOT / "references/standalone_etymology_confirmation_protocol.md"
PINS = {
    PROTOCOL: "87da6b47c84470eae241f42ee12cb5d5c1faf59993415ed5a47873567aeb080b",
    selector.RECEIPT: "ac7a84f56c9b9dcf8e767a11a506b4d724487bd5e0c769ea756428e0bb37c062",
    FIT: "540b7c82f5c401d97330ebdc1d8659a6dbb98077c8d51f785521dac90611de5b",
    READER: "c943f3f56e55b50e84f2b06384372addc5fd19637cf5eeb086a8cae384c54e06",
    ROOT
    / "ilm/visual_lm/reason_passage.py": "d3354836da6e6f9767bb82056a34ba817ebe66954711b90b9b1d2d4d1f8cb4fe",
}
ARMS = ("selected_quote", "selected_restored", "whole_quote", "whole_restored")
AXES = ("grounded", "standalone", "two_sentences", "unsupported")


def pins():
    old = load(selector.RECEIPT)
    fit = load(FIT)
    pinned = {
        **PINS,
        **selector.PINS,
        Path(selector.__file__): old["script_sha256"],
        MODEL / CHECKPOINT: fit["checkpoint_sha256"],
        selector.INPUTS / "pages.json": old["pages_sha256"],
        selector.INPUTS / "question.png": old["question_sha256"],
        **{
            FIT_WORK / n: fit["private_files"][n]
            for n in ("training.jsonl", "holdout.json")
        },
        **{
            ROOT / n: h
            for n, h in fit["bindings"].items()
            if n
            in (
                "ilm/visual_lm/attested_openings.py",
                "ilm/visual_lm/natural_reason.py",
                "scripts/natural_reason_data.py",
            )
        },
    }
    for p, h in pinned.items():
        check(p, h)
    return {str(p.relative_to(ROOT)): h for p, h in pinned.items()}


def original_roster(old):
    # Rebuild the untruncated order with the initiator's functions and validate the
    # classification of the whole release, the roster size and the initial 16.
    excluded, raw_exclusions = selector.exclusions()
    resolved = set()
    reasons = Counter()
    candidates = []
    with gzip.open(prior.SHARD, "rt", encoding="utf8") as f:
        for idx, r in enumerate(map(json.loads, f)):
            h, s = r["word"], r["text"]
            raw = prior.text_sha(s)
            if raw in raw_exclusions:
                resolved.add(raw)
                excluded["reason_paragraph"].add(selector.norm_sha(s))
            family = selector.norm_sha(h)
            if int(family, 16) % 5 != 4:
                reasons["training_bucket"] += 1
            elif not 15 <= len(s.split()) <= 80:
                reasons["source_length"] += 1
            elif not prior.MARK.search(" ".join(s.split())):
                reasons["no_registered_reason_cue"] += 1
            else:
                order = prior.text_sha(
                    selector.PREFIX + prior.norm(s) + "\n" + prior.norm(h)
                )
                candidates.append(
                    dict(
                        head=h,
                        source=s,
                        sense=r.get("etymology_number"),
                        release_row=idx,
                        order_sha256=order,
                        family=family,
                        normalized_source_sha256=selector.norm_sha(s),
                        source_sha256=raw,
                    )
                )
    families, paras, eligible = set(), set(), []
    for r in sorted(candidates, key=lambda a: (a["order_sha256"], a["release_row"])):
        family, s = r["family"], r["normalized_source_sha256"]
        rejection = next(
            (
                k
                for k, v in excluded.items()
                if (family if k.endswith("_head") else s) in v
            ),
            None,
        )
        if rejection is None:
            if not prior.norm(r["head"]) or not all(
                prior.visible(c)
                for c in set(r["head"] + r["source"])
                if not c.isspace()
            ):
                rejection = "unrenderable"
            elif family in families:
                rejection = "duplicate_head"
            elif s in paras:
                rejection = "duplicate_paragraph"
        if rejection:
            reasons[rejection] += 1
        else:
            families.add(family)
            paras.add(s)
            eligible.append(dict(r, prior_rank=len(eligible) + 1))
    require(
        resolved == raw_exclusions
        and reasons == Counter(old["counts"]["classification_in_priority_order"])
        and len(eligible) == old["counts"]["eligible_distinct"],
        "Original population did not reproduce",
    )
    require(
        all(
            all(
                a[k] == b[k]
                for k in (
                    "release_row",
                    "family",
                    "order_sha256",
                    "normalized_source_sha256",
                )
            )
            for a, b in zip(eligible[:16], old["cases"][:16], strict=True)
        ),
        "Original prefix did not reproduce",
    )
    return eligible


def choose(old):
    roster = original_roster(old)
    banned = {}
    for name, rows in (
        (
            "fit",
            map(json.loads, (FIT_WORK / "training.jsonl").read_text().splitlines()),
        ),
        ("mechanism", load(FIT_WORK / "holdout.json")),
    ):
        records = list(rows)
        banned[name] = (
            set(r["family"] for r in records),
            set(r["paragraph_sha"] for r in records),
            {prior.norm(" ".join(r["words"])) for r in records},
        )
    old_sources = {
        r["normalized_source_sha256"] for r in load(selector.INPUTS / "pages.json")
    }
    matches = Counter()
    removed = []
    included = []
    for r in roster[16:]:
        history = []
        padded = " " + prior.norm(r["source"]) + " "
        if r["normalized_source_sha256"] in old_sources:
            history.append("initial_panel_paragraph")
        for name, (heads, paragraphs, clauses) in banned.items():
            if r["family"] in heads:
                history.append(name + "_head")
            if r["normalized_source_sha256"] in paragraphs:
                history.append(name + "_paragraph")
            if any(" " + s + " " in padded for s in clauses):
                history.append(name + "_authored_clause")
        if history:
            matches.update(history)
            removed.append(dict(prior_rank=r["prior_rank"], reasons=history))
        else:
            included.append(r)
    require(len(included) >= 24, "Insufficient unexposed roster")
    return included[:24], dict(
        previous_distinct=len(roster),
        first_skipped=16,
        remaining_eligible=len(included),
        excluded_rows=removed,
        overlapping_reasons=dict(matches),
        ban_sizes={
            n: dict(heads=len(h), paragraphs=len(p), authored_clauses=len(c))
            for n, (h, p, c) in banned.items()
        },
    )


def prepare(stage):
    bindings = pins()
    old = load(selector.RECEIPT)
    chosen, counts = choose(old)
    question = (selector.INPUTS / "question.png").read_bytes()
    require(read_answer(question) == [runs(QUESTION)], "Question pixels differ")
    with ZipFile(stage / "inputs.zip", "w") as z:
        pictures = Pictures(z)
        pictures.put("question.png", question)
        for i, r in enumerate(chosen):
            r["case"] = f"s{i:02d}"
            png = prior.as_png(page(r))
            check_page(png, r)
            r["member"] = pictures.put(f"{i:03d}/source.png", png)
            r["png_sha256"] = digest(png)
    write_json(stage / "pages.json", chosen)
    sources = dict(
        protocol=PINS[PROTOCOL],
        script=file_hash(Path(__file__)),
        pins=bindings,
        release=old["release"],
        counts=counts,
        original_exclusions=old["counts"],
        bucket=old["bucket"],
        order=old["order"],
        question=QUESTION,
        question_sha256=digest(question),
        roster=[{k: v for k, v in r.items() if k != "source"} for r in chosen],
        private={n: file_hash(stage / n) for n in ("inputs.zip", "pages.json")},
    )
    write_json(stage / "sources.json", sources)
    for n in sources["private"]:
        (stage / n).replace(WORK / n)
    (stage / "sources.json").replace(PUBLIC / "sources.json")
    return {"frozen": len(chosen), "prior_ranks": [r["prior_rank"] for r in chosen]}


def verify_sources():
    sources = load(PUBLIC / "sources.json")
    require(sources["pins"] == pins(), "Bound inputs changed")
    check(Path(__file__), sources["script"])
    for n, h in sources["private"].items():
        check(WORK / n, h)
    return sources


def verify_operations(writer, head, words, groups, meta):
    chunks = writer.group(words)
    require(sum(chunks, []) == words, "Grouping discarded evidence")
    for group, src, op in zip(groups, chunks, meta["clauses"], strict=True):
        n = op["inserted_words"]
        require(
            group[n + 1 :] == src[1:] and group[n][1024:] == src[0][1024:],
            "Protected suffix changed",
        )
        first = src[0][:1024]
        expected = writer.lower.get(first, first) if op["recase_initial"] else first
        require(group[n][:1024] == expected, "Unwitnessed first-glyph change")
        if op["head_pointer"]:
            prefix = list(head)
            if op["head_pointer"] == 2:
                c = prefix[0][:1024]
                prefix[0] = writer.upper.get(c, c) + prefix[0][1024:]
            require(group[: len(prefix)] == prefix, "Live head pointer disagrees")
        require((group != src) == op["changed"], "Edit trace disagrees")
    return len(chunks)


def emit(stage):
    start = time.monotonic()
    signal.alarm(300)
    sources = verify_sources()
    pages = load(WORK / "pages.json")
    reader = PassageReader(READER)
    writer = OpeningWriter(MODEL)
    decoder = Readback([{"text": r["head"] + " " + r["source"]} for r in pages])
    blind, ledger = [], []
    counts = Counter()
    with ZipFile(WORK / "inputs.zip") as ins, ZipFile(
        stage / "output.zip", "w"
    ) as archive:
        pics = Pictures(archive)
        q = ins.read("question.png")
        require(
            digest(q) == sources["question_sha256"]
            and read_answer(q) == [runs(QUESTION)],
            "Question mismatch",
        )
        pics.put("question.png", q)
        question = raster(q)
        for r in pages:
            case = r["case"]
            raw = ins.read(r["member"])
            require(digest(raw) == r["png_sha256"], "Page changed")
            check_page(raw, r)
            pics.put(r["member"], raw)
            img = raster(raw)
            hdr, *lines = read_runs(img)
            body = sum(lines, [])
            selected, (lo, hi) = reader.answer(img, question)
            require(
                selected == body[lo : hi + 1] and 0 <= lo <= hi < len(body),
                "Invalid passage pointer",
            )
            choices = {}
            arms = {}
            for arm in ARMS:
                words = selected if arm.startswith("selected") else body
                if arm.endswith("quote"):
                    groups, meta = [words], {}
                else:
                    groups, meta = writer.answer(hdr, words, "context")
                    counts[arm + "_clauses_verified"] += verify_operations(
                        writer, hdr, words, groups, meta
                    )
                    counts[arm + "_changed"] += int(meta["changed"])
                png = answer_png(groups)
                member = pics.put(r["member"].replace("source.png", arm + ".png"), png)
                actual = read_answer(archive.read(member))
                require(actual == groups, "Actual emitted pixels differ")
                rendered = decoder.decode(actual, r["head"] + " " + r["source"])
                require(
                    answer_png([runs(s) for s in rendered]) == png,
                    "Masked reading differs from pixels",
                )
                wording = " ".join(" ".join(rendered).split())
                choice = digest(
                    ("standalone-etymology|" + case + "\0" + wording).encode()
                )[:24]
                require(
                    choices.setdefault(choice, wording) == wording,
                    "Opaque ID collision",
                )
                arms[arm] = dict(
                    member=member,
                    sha256=digest(png),
                    response=choice,
                    readback=rendered,
                    operations=meta,
                )
            ledger.append(
                dict(
                    case=case,
                    whole_words=len(body),
                    selected_words=len(selected),
                    interval=[int(lo), int(hi)],
                    arms=arms,
                    source_member=r["member"],
                )
            )
            blind.append(
                dict(
                    case=case,
                    head=r["head"],
                    source=r["source"],
                    question=QUESTION,
                    choices=dict(sorted(choices.items())),
                )
            )
    write_json(stage / "ledger.json", ledger)
    write_json(stage / "blind.json", blind)
    halves = {
        k: sum(len(row["choices"]) for row in blind[i::2])
        for i, k in enumerate(("even", "odd"))
    }
    require(
        len(pics.hashes) == 121 and len(pages) == len(blind) == 24, "Incomplete imaging"
    )
    result = dict(
        sources=file_hash(PUBLIC / "sources.json"),
        fit=file_hash(FIT),
        reader=file_hash(READER),
        writer=file_hash(MODEL / CHECKPOINT),
        corpus=file_hash(prior.SHARD),
        script=file_hash(Path(__file__)),
        blind=file_hash(stage / "blind.json"),
        ledger=file_hash(stage / "ledger.json"),
        archive=file_hash(stage / "output.zip"),
        members=pics.hashes,
        pages=24,
        outputs=96,
        unique_readings=sum(halves.values()),
        masked_by_half=halves,
        mechanics=counts,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        seconds=time.monotonic() - start,
        limit_seconds=300,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    write_json(stage / "emissions.json", result)
    (stage / "output.zip").replace(ARCHIVE)
    for n in ("ledger.json", "blind.json"):
        (stage / n).replace(WORK / n)
    (stage / "emissions.json").replace(PUBLIC / "emissions.json")
    signal.alarm(0)
    return {
        k: result[k]
        for k in (
            "pages",
            "outputs",
            "unique_readings",
            "masked_by_half",
            "blind",
            "seconds",
        )
    }


def verify_emissions():
    verify_sources()
    em = load(PUBLIC / "emissions.json")
    for p, key in (
        (PUBLIC / "sources.json", "sources"),
        (WORK / "ledger.json", "ledger"),
        (WORK / "blind.json", "blind"),
        (ARCHIVE, "archive"),
        (MODEL / CHECKPOINT, "writer"),
        (READER, "reader"),
        (FIT, "fit"),
    ):
        check(p, em[key])
    with ZipFile(ARCHIVE) as z:
        require(
            len(z.namelist()) == len(em["members"]) == 121
            and set(z.namelist()) == set(em["members"]),
            "Archive coverage",
        )
        for n, h in em["members"].items():
            require(digest(z.read(n)) == h, "Image hash mismatch")
    return em


def aggregate(stage):
    em = verify_emissions()
    pages = load(WORK / "pages.json")
    blind = load(WORK / "blind.json")
    ledger = load(WORK / "ledger.json")
    votes = {}
    assessors = {}
    for i, half in enumerate(("even", "odd")):
        path = PUBLIC / f"grades_{half}.json"
        blob = path.read_bytes()
        grades = json.loads(blob)
        expected = {(r["case"], c) for r in blind[i::2] for c in r["choices"]}
        require(
            len(grades) == len(expected)
            and {(g["case"], g["id"]) for g in grades} == expected,
            "Incorrect masked review coverage",
        )
        for g in grades:
            require(
                all(type(g[k]) is bool for k in AXES)
                and isinstance(g["note"], str)
                and g["note"].strip(),
                "Invalid grade",
            )
            require(
                not g["standalone"] or (g["grounded"] and not g["unsupported"]),
                "Inconsistent standalone credit",
            )
            votes[g["case"], g["id"]] = g
        assessors[half] = digest(blob)
    cases = {}
    examples = {}
    for p, b, l in zip(pages, blind, ledger, strict=True):
        case = p["case"]
        require(
            case == b["case"] == l["case"] and set(l["arms"]) == set(ARMS),
            "Broken case binding",
        )
        cases[case] = {}
        for arm, a in l["arms"].items():
            wording = b["choices"][a["response"]]
            require(
                wording == " ".join(" ".join(a["readback"]).split()),
                "Masked wording mismatch",
            )
            grade = votes[case, a["response"]]
            s = {k: grade[k] for k in AXES}
            # Same whole-word contiguous-quotation definition as the original endpoint.
            original = " " + " ".join(p["source"].split()) + " "
            new = " " + wording + " " not in original
            complete = s["two_sentences"] and s["grounded"] and not s["unsupported"]
            s.update(
                new_wording=new,
                new_standalone=new and s["standalone"],
                complete_two=complete,
                new_complete_two=new and complete,
            )
            cases[case][arm] = s
            selection = examples.setdefault(
                arm, dict(first=None, first_standalone_failure=None)
            )
            ex = dict(
                case=case,
                source=l["source_member"],
                output=a["member"],
                response=a["response"],
            )
            if selection["first"] is None:
                selection["first"] = ex
            if not s["standalone"] and selection["first_standalone_failure"] is None:
                selection["first_standalone_failure"] = ex
    measures = (
        *AXES,
        "new_wording",
        "new_standalone",
        "complete_two",
        "new_complete_two",
    )
    totals = {
        a: dict(
            denominator=len(cases),
            **{k: sum(c[a][k] for c in cases.values()) for k in measures},
        )
        for a in ARMS
    }
    paired = {}
    for control, candidate in combinations(ARMS, 2):
        metrics = {}
        for k in measures:
            gains = [
                case
                for case, c in cases.items()
                if c[candidate][k] and not c[control][k]
            ]
            losses = [
                case
                for case, c in cases.items()
                if c[control][k] and not c[candidate][k]
            ]
            metrics[k] = dict(
                gained=len(gains),
                lost=len(losses),
                net=len(gains) - len(losses),
                gain_cases=gains,
                loss_cases=losses,
            )
        paired[candidate + "_vs_" + control] = metrics
    q, s, w = (
        totals[a] for a in ("selected_quote", "selected_restored", "whole_restored")
    )
    primary = dict(
        six_net_standalone=s["standalone"] - q["standalone"] >= 6,
        six_new_standalone=s["new_standalone"] >= 6,
        grounded_maintained=s["grounded"] >= q["grounded"],
        unsupported_not_increased=s["unsupported"] <= q["unsupported"],
    )
    secondary = dict(
        more_standalone=w["standalone"] > s["standalone"],
        unsupported_not_increased=w["unsupported"] <= s["unsupported"],
    )
    result = dict(
        protocol=PINS[PROTOCOL],
        sources=em["sources"],
        emissions=file_hash(PUBLIC / "emissions.json"),
        archive=em["archive"],
        blind=em["blind"],
        review_sha256=assessors,
        unique_judgments=len(votes),
        counts=totals,
        cases=cases,
        paired=paired,
        primary=dict(conditions=primary, confirmed=all(primary.values())),
        secondary=dict(conditions=secondary, prefer_whole_page=all(secondary.values())),
        examples=examples,
        grading="Two disjoint, arm-masked model-based readings. One judgment per distinct wording within a source.",
        new_wording="The answer is absent as a contiguous sequence of original source words, ignoring whitespace and display groups.",
        complete_two="Grounded and two_sentences and without unsupported assertions.",
    )
    write_json(stage / "result.json", result)
    (stage / "result.json").replace(PUBLIC / "result.json")
    return {k: result[k] for k in ("counts", "primary", "secondary")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "emit", "aggregate"))
    phase = parser.parse_args().phase
    WORK.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = (
            PUBLIC
            / {
                "prepare": "sources.json",
                "emit": "emissions.json",
                "aggregate": "result.json",
            }[phase]
        )
        if dest.exists():
            if phase == "prepare":
                verify_sources()
            elif phase == "emit":
                verify_emissions()
            else:
                result = load(dest)
                verify_emissions()
                check(PUBLIC / "emissions.json", result["emissions"])
                for half, h in result["review_sha256"].items():
                    check(PUBLIC / f"grades_{half}.json", h)
            print("Verified sealed", dest)
            return
        with TemporaryDirectory(dir=WORK) as td:
            info = {"prepare": prepare, "emit": emit, "aggregate": aggregate}[phase](
                Path(td)
            )
        print(json.dumps(info))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
