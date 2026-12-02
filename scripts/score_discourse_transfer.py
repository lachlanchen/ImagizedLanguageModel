"""Mask, freeze and score the registered terminal DiscoFuse dictionary comparison."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/discofuse_paired_writer"
PUBLIC = ROOT / "references/evidence"
ARCHIVES = ROOT / "publication/ilm-nature/evidence"
RELEASES = {
    "visual_boundary_origins": "b2ec980a1948d604e2af5fcf9078f5000d3a631bc19a2c93e238c552f9eb5de2",
    "grounded_ink_pages": "d51da23d4d0916c6331c2613da404bdb415917153e8bb8b349e7000d7690d1b7",
}
ORIGINS, INK = "visual_boundary_origins", "grounded_ink_eval"
OLD_ASSESSMENTS = {
    ORIGINS: "2ecf709f95a40a7a0bfbf17611bff4091b65bbce053c72292d65ae399d057b7d",
    INK: "f7454167bf4e1b4ef4909f10206e29663c851aea97340ca7b26b4643eb239c07",
}
INK_INPUTS = "5f138e613c7e3434aeb0f92161a9bd7d9aa2cd7a36c9ec24df8723dc384fc70e"
ARMS = ("reader", "ordinary", "paired")
IDS = tuple(f"review-{i:03d}" for i in range(144))
LEAVES = ("source", "question", "answer")
# A frozen, one-sentence answer. Only the form judgment is logically determined.
ONE_SENTENCE = (
    "9b079d402178d5ac7b733d4514d8c270e58a606969e5709e0a9961bf82255d97",
    "06883adafe1cd29fe998fec7ad2a174c1cfbd7ba967c4e64b6e7ad1619053f2c",
)
RUBRIC = {
    "grounded": "Does the reply give this page’s actual explanation of the name or sense, with the right participants, attribution and degree of certainty?",
    "grammatical_both": "Does the reply consist of two independently grammatical explanatory sentences? Judge the printed language, including fragments and repetitions.",
    "unsupported": "Does the reply introduce any factual claim the depicted page does not support?",
    "change_correct": "When a focus is supplied, does the answer express this version’s specific claim and scope? A statement equally compatible with the other version earns false. Use null on pages without a focus.",
    "note": "Briefly identify what this answer preserves or loses. Judge each answer against its own depicted page.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path, expected=None):
    data = path.read_bytes()
    require(expected is None or digest(data) == expected, f"Changed {path.name}")

    def unique_keys(items):
        result = dict(items)
        require(len(result) == len(items), f"Duplicate JSON key in {path.name}")
        return result

    return json.loads(data, object_pairs_hook=unique_keys)


def publish(path, value):
    """Publish complete bytes once. A retry can only confirm the original bytes."""
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(path.read_bytes() == data, f"Different frozen {path.name} already exists")
    return digest(data)


@dataclass(frozen=True)
class Page:
    case: str
    panel: str
    source: str
    question: str
    original_answer: str
    focus: str | None = None
    pair: int | None = None


def roster():
    """Link each pictured version to the sealed intervention via its actual edit."""
    inputs = load(PUBLIC / INK / "inputs.json", INK_INPUTS)
    base = ROOT / "artifacts" / INK
    rows = load(base / inputs["source_page_manifest"], inputs["files"]["inputs/pages.json"])
    edits = load(base / inputs["interventions"], inputs["files"]["inputs/interventions.json"])
    by_case = {r["case"]: r for r in rows}
    require(len(edits) == 8 and len(rows) == len(by_case) == 24, "Invalid edit roster")
    focuses = {}
    for i, edit in enumerate(edits):
        n, h = (by_case[f"{i:02}/{version}"] for version in ("natural", "hypothetical"))
        start, end = edit["start"], edit["end"]
        require(
            edit["index"] == i
            and n["source"][start:end] == edit["old"]
            and n["source"][:start] + edit["new"] + n["source"][end:] == h["source"],
            "Edit does not reconstruct the changed page",
        )
        for row, label, key in ((n, "original_fact", "original_sha256"), (h, "edited_fact", "edited_sha256")):
            require(
                digest(row["source"].encode()) == row["source_sha256"] == edit[key]
                and row["expected_change_fact"] == edit[label]
                and edit[label],
                "Focus binding mismatch",
            )
            focuses[row["case"]] = (edit[label], i)

    pages = {}
    for release, expected in RELEASES.items():
        path = ARCHIVES / (release + ".zip")
        require(file_hash(path) == expected, f"Changed {release} archive")
        with ZipFile(path) as archive:
            if release == ORIGINS:
                question = digest(archive.read("question.png"))
                for i in range(24):
                    case = f"origin/{i:03}"
                    pages[case] = Page(
                        case,
                        "origins24",
                        digest(archive.read(case + "/page.png")),
                        question,
                        digest(archive.read(case + "/reader.png")),
                    )
            else:
                question = digest(archive.read("inputs/question.png"))
                require(question == inputs["question_sha256"], "Changed question")
                for row in rows:
                    family = row["case"]
                    version = row["version"]
                    require(
                        family == f"{row['index']:02}/{version}" and version in ("natural", "hypothetical"),
                        "Wrong page version",
                    )
                    source = digest(archive.read(row["member"]))
                    focus, index = focuses.get(family, (None, None))
                    require(
                        source == row["page_sha256"] and focus == row["expected_change_fact"], "Wrong source"
                    )
                    case = "natural-edits/" + family
                    pages[case] = Page(
                        case,
                        version,
                        source,
                        question,
                        digest(archive.read(f"outputs/{family}/reader.png")),
                        focus,
                        index,
                    )
    require(
        Counter(p.panel for p in pages.values()) == {"origins24": 24, "natural": 16, "hypothetical": 8}
        and len({p.source for p in pages.values()}) == 48,
        "Invalid source roster",
    )
    return pages


def members(archive, expected):
    names = archive.namelist()
    require(len(names) == len(expected) and set(names) == expected, "Duplicate, missing or extra ZIP member")


def ink(data):
    with Image.open(BytesIO(data)) as im:
        require(im.format == "PNG" and im.mode == "L", "Expected a native grayscale PNG")
        return im.getextrema()[0] < 255


def inspect_mask(packet, pages):
    # Hash the output files as opaque bytes. Only score() parses the terminal ledger.
    bindings = {name: file_hash(packet / name) for name in ("review.zip", "answers.zip", "emissions.json")}
    sources = {p.source: p for p in pages.values()}
    rows, blanks, seen = [], set(), Counter()
    with ZipFile(packet / "review.zip") as archive:
        members(archive, {f"{rid}/{leaf}.png" for rid in IDS for leaf in LEAVES})
        for rid in IDS:
            paths = {leaf: f"{rid}/{leaf}.png" for leaf in LEAVES}
            data = {leaf: archive.read(path) for leaf, path in paths.items()}
            hashes = {leaf: digest(b) for leaf, b in data.items()}
            page = sources.get(hashes["source"])
            require(
                page is not None and hashes["question"] == page.question, f"Unknown source/question at {rid}"
            )
            if not ink(data["answer"]):
                blanks.add(rid)
            seen[page.case] += 1
            rows.append(dict(id=rid, png=paths, sha256=hashes, expected_change_fact=page.focus))
    require(seen == dict.fromkeys(pages, 3), "Need three choices on each registered page")
    # Give each focused page a companion source image, without linking any answers.
    images = {r["sha256"]["source"]: r["png"]["source"] for r in rows}
    for r in rows:
        page = sources[r["sha256"]["source"]]
        if page.pair is not None:
            companion = next(p for p in pages.values() if p.pair == page.pair and p.case != page.case)
            r["companion_source_png"] = images[companion.source]
        r["verdict"] = dict.fromkeys(RUBRIC)
    return dict(packet_sha256=bindings, rubric=RUBRIC, rows=rows), blanks


def validate_votes(template, filled, blanks):
    require(
        isinstance(filled, dict)
        and set(filled) == set(template)
        and all(filled[k] == template[k] for k in ("packet_sha256", "rubric")),
        "Wrong review form",
    )
    require(
        isinstance(filled["rows"], list) and len(filled["rows"]) == len(template["rows"]), "Incomplete review"
    )
    credited = set()
    for slot, row in zip(template["rows"], filled["rows"], strict=True):
        rid = slot["id"]
        require(
            isinstance(row, dict)
            and set(row) == set(slot)
            and all(row[k] == slot[k] for k in slot if k != "verdict"),
            f"Changed review binding at {rid}",
        )
        v = row["verdict"]
        require(
            isinstance(v, dict)
            and set(v) == set(RUBRIC)
            and all(isinstance(v[k], bool) for k in ("grounded", "grammatical_both", "unsupported"))
            and isinstance(v["note"], str)
            and v["note"].strip(),
            f"Incomplete verdict at {rid}",
        )
        focus = slot["expected_change_fact"]
        require(
            (v["change_correct"] is None if focus is None else isinstance(v["change_correct"], bool)),
            f"Wrong focus verdict at {rid}",
        )
        if rid in blanks:
            require(not any(v[k] for k in RUBRIC if k != "note"), f"Blank answer credited at {rid}")
        if (row["sha256"]["source"], row["sha256"]["answer"]) == ONE_SENTENCE:
            require(
                not v["grammatical_both"], f"Two sentences credited on a verified single sentence at {rid}"
            )
        if v["change_correct"] is True:
            credited.add((slot["sha256"]["source"], slot["sha256"]["answer"]))
    # Each page has three masked source paths. Compare by source digest so a
    # shared answer cannot get credit on opposite focuses via a different path.
    source_hash = {r["png"]["source"]: r["sha256"]["source"] for r in template["rows"]}
    for row in filled["rows"]:
        if row["verdict"]["change_correct"] is True:
            other = source_hash[row["companion_source_png"]]
            require(
                (other, row["sha256"]["answer"]) not in credited,
                "Identical answer credited for both versions of a changed fact",
            )


def prepare(packet):
    template, _ = inspect_mask(packet, roster())
    return publish(packet / "scoring/form.json", template)


def checked_form(packet, pages):
    template, blanks = inspect_mask(packet, pages)
    require(load(packet / "scoring/form.json") == template, "Packet changed after form generation")
    return template, blanks


def freeze(packet, filled_path):
    template, blanks = checked_form(packet, roster())
    filled = load(filled_path)
    validate_votes(template, filled, blanks)
    return publish(packet / "scoring/frozen.json", filled)


def terminal_models(packet, weights):
    require(set(weights) == set(ARMS[1:]), "Wrong terminal arms")
    receipts = {}
    for arm in ARMS[1:]:
        run = packet.parent / arm
        path = run / "complete.json"
        receipts[arm] = file_hash(path)
        done = load(path, receipts[arm])
        require(
            done["arm"] == arm
            and done["reason"] == "final"
            and done["families"] == 1_000_000
            and done["steps"] == 62_500
            and done["sequences"] == 2_000_000
            and file_hash(run / "model.safetensors") == done["weights_sha256"] == weights[arm]
            and file_hash(run / "motors.zip") == done["motors_sha256"],
            f"Incomplete terminal export for {arm}",
        )
    return receipts


def trace_check(trace, arm):
    if arm == "reader":
        require(trace == {"archived_passage": True}, "Wrong archived passage trace")
        return None  # No learned stop decision.
    require(isinstance(trace.get("stopped"), bool), "Missing stop verdict")
    actions, logp = trace["trace"], trace["logp"]
    require(
        1 <= len(actions) == trace["steps"] == len(logp) <= 100
        and all(isinstance(a, int) and not isinstance(a, bool) and a >= -2 for a in actions)
        and -1 not in actions[:-1]
        and trace["stopped"] == (actions[-1] == -1)
        and (trace["stopped"] or len(actions) == 100)
        and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in logp),
        "Incomplete decoder trace",
    )
    return trace["stopped"]


def credits(v):
    # Fact retention is meaningful even if another sentence introduces an error.
    fact = v["grounded"] and v["change_correct"] is not False
    supported = fact and not v["unsupported"]
    return dict(naming_fact=fact, supported_fact=supported, complete=supported and v["grammatical_both"])


def paired_counts(records, pages, arm):
    families = {}
    for page in pages.values():
        if page.pair is not None:
            families.setdefault(page.pair, {})[page.panel] = records[page.case][arm]
    require(set(families) == set(range(8)), "Missing edit families")
    details = []
    for i, sides in sorted(families.items()):
        n, h = sides["natural"], sides["hypothetical"]
        both = all(r["supported_fact"] and r["change_correct"] is True for r in (n, h))
        details.append(
            dict(
                index=i,
                kind="scope" if i in (0, 1) else "claim",
                natural_focus=n["change_correct"],
                changed_focus=h["change_correct"],
                both_preserved=both,
                both_complete=both and n["complete"] and h["complete"],
                changed_png=n["answer_sha256"] != h["answer_sha256"],
            )
        )
    strata = {}
    for name in ("all", "scope", "claim"):
        subset = [d for d in details if name == "all" or d["kind"] == name]
        strata[name] = dict(
            scheduled=len(subset),
            **{k: sum(d[k] for d in subset) for k in ("both_preserved", "both_complete", "changed_png")},
        )
    return dict(counts=strata, families=details)


def summarize(records, pages):
    counts, pairs = {}, {}
    fields = ("grounded", "naming_fact", "supported_fact", "grammatical_both", "unsupported", "complete")
    for arm in ARMS:
        counts[arm] = {}
        for panel in ("origins24", "natural", "hypothetical"):
            rows = [records[p.case][arm] for p in pages.values() if p.panel == panel]
            counts[arm][panel] = dict(
                scheduled=len(rows),
                **{k: sum(r[k] for r in rows) for k in fields},
                focus_assessed=sum(r["change_correct"] is not None for r in rows),
                focus_preserved=sum(r["change_correct"] is True for r in rows),
                decoded_stops=sum(r["stopped"] is True for r in rows) if arm != "reader" else None,
            )
        pairs[arm] = paired_counts(records, pages, arm)
    observed = counts["paired"]["origins24"]
    measurements = (
        ("complete_origins", observed["complete"], 12, 24),
        ("naming_facts", observed["naming_fact"], 20, 24),
        ("both_versions", pairs["paired"]["counts"]["all"]["both_preserved"], 6, 8),
    )
    gates = {
        k: dict(observed=n, minimum=low, denominator=d, passed=n >= low) for k, n, low, d in measurements
    }
    return dict(
        counts=counts,
        pairs=pairs,
        thresholds=gates,
        qualified=all(r["passed"] for r in gates.values()),
        ordinary_matches_paired_two_sentences_on_origins24=(
            counts["ordinary"]["origins24"]["grammatical_both"] == observed["grammatical_both"]
        ),
        ordinary_follows_fewer_changes=(
            pairs["ordinary"]["counts"]["all"]["both_preserved"]
            < pairs["paired"]["counts"]["all"]["both_preserved"]
        ),
    )


def score(packet, seal):
    pages = roster()
    frozen = load(packet / "scoring/frozen.json", seal)
    form, blanks = checked_form(packet, pages)
    validate_votes(form, frozen, blanks)
    bindings = form["packet_sha256"]
    emitted = load(packet / "emissions.json", bindings["emissions.json"])
    require(
        emitted["cases"] == 48
        and emitted["sources"] == RELEASES
        and emitted["raw"] == bindings["answers.zip"]
        and emitted["blind"] == bindings["review.zip"],
        "Wrong emissions receipt",
    )
    receipts = terminal_models(packet, emitted["weights"])
    slots = {r["id"]: r for r in frozen["rows"]}
    ledger = emitted["ledger"]
    require(
        len(ledger) == len(slots)
        and {r["review"] for r in ledger} == set(slots)
        and {(r["case"], r["arm"]) for r in ledger} == {(c, a) for c in pages for a in ARMS},
        "Wrong emission ledger coverage",
    )
    cases = {c: {} for c in pages}
    with ZipFile(packet / "answers.zip") as named:
        members(named, {f"{c}/{a}.png" for c in pages for a in ARMS})
        for rec in ledger:
            page, arm, rid = pages[rec["case"]], rec["arm"], rec["review"]
            slot = slots[rid]
            answer = digest(named.read(f"{page.case}/{arm}.png"))
            require(
                slot["sha256"] == dict(source=page.source, question=page.question, answer=answer)
                and answer == rec["pixels_file_sha256"],
                f"Masked/named binding mismatch at {rid}",
            )
            if arm == "reader":
                require(answer == page.original_answer, "Reader output differs from the archived selection")
            stopped = trace_check(rec["trace"], arm)
            verdict = slot["verdict"]
            cases[page.case][arm] = dict(
                id=rid, answer_sha256=answer, **verdict, **credits(verdict), stopped=stopped
            )
    result = dict(
        verdict_sha256=seal,
        packet_sha256=bindings,
        sources=RELEASES,
        weights=emitted["weights"],
        terminal_receipts=receipts,
        cases=cases,
        **summarize(cases, pages),
    )
    return publish(packet / "scoring/result.json", result)


def historical_check():
    """Recount the original votes on their exact PNGs, using the original rubrics."""
    pages = roster()
    control = pages["origin/001"]
    require((control.source, control.original_answer) == ONE_SENTENCE, "Historical control address changed")
    report = {}
    for study, release, arms in (
        (ORIGINS, ORIGINS, ("reader", "literal", "learned")),
        (INK, "grounded_ink_pages", ("reader", "ordinary", "witnessed")),
    ):
        older = study == ORIGINS
        base = PUBLIC / study
        assessment = load(base / "assessment.json", OLD_ASSESSMENTS[study])
        grade_files = {"masked_reviews.json": assessment["review"]} if older else assessment["grade_sha256"]
        grades = [r for filename, expected in grade_files.items() for r in load(base / filename, expected)]
        votes = {(r["case"], r["id"]): r for r in grades}
        require(len(grades) == len(votes), "Duplicate historical verdict")
        records, seen = {}, set()
        with ZipFile(ARCHIVES / (release + ".zip")) as archive:
            for page in pages.values():
                if (page.panel == "origins24") != older:
                    continue
                case = page.case.removeprefix("natural-edits/")
                masked = (
                    case if older else digest(f"grounded-ink-mask-page-1|{case}|{page.source}".encode())[:16]
                )
                records[page.case] = {}
                for arm in arms:
                    member = f"{case}/{arm}.png" if older else f"outputs/{case}/{arm}.png"
                    raw = archive.read(member)
                    answer = digest(raw)
                    prefix = "masked-origin-answer-1" if older else "grounded-ink-mask-choice-1"
                    key = (masked, digest(f"{prefix}|{masked}|{answer}".encode())[:20])
                    seen.add(key)
                    v = votes[key]
                    old = assessment["cases"][case][arm]
                    require(
                        all(old[k] == v[k] for k in ("grounded", "grammatical_both")),
                        "Archived verdict differs from the published case",
                    )
                    require(
                        ink(raw) or not (v["grounded"] or v["grammatical_both"]), "Blank historical credit"
                    )
                    if (page.source, answer) == ONE_SENTENCE:
                        require(not v["grammatical_both"], "Historical single-sentence control changed")
                    if older:
                        rec = dict(
                            grounded=v["grounded"],
                            grammatical_both=v["grammatical_both"],
                            complete=v["grounded"] and v["grammatical_both"],
                        )
                    else:
                        require(
                            old["id"] == key[1]
                            and v["change_correct"] == old["change_correct"]
                            and v["extraneous"] == old["extraneous"]
                            and (v["change_correct"] is None) == (page.focus is None),
                            "Archived edit mismatch",
                        )
                        supported = v["grounded"] and not v["extraneous"]
                        rec = dict(
                            grounded=v["grounded"],
                            grammatical_both=v["grammatical_both"],
                            supported_fact=supported,
                            change_correct=v["change_correct"],
                            preserved=supported and v["change_correct"] is True,
                            complete=supported and v["grammatical_both"] and old["stopped"] and ink(raw),
                            extraneous=v["extraneous"],
                            answer_sha256=answer,
                        )
                        require(rec["preserved"] == old["preserved"], "Changed historical focus credit")
                    require(rec["complete"] == old["complete"], "Changed historical complete credit")
                    records[page.case][arm] = rec

        require(seen == set(votes) and len(records) == 24, "Wrong historical verdict coverage")
        counts, pairs = {}, {}
        for arm in arms:
            counts[arm] = {}
            for panel in ("origins24",) if older else ("natural", "hypothetical"):
                rows = [v[arm] for c, v in records.items() if pages[c].panel == panel]
                fields = ("grounded", "grammatical_both", "complete") + (
                    () if older else ("extraneous", "preserved")
                )
                totals = {k: sum(r[k] for r in rows) for k in fields}
                published = assessment["counts"][arm] if older else assessment["counts"][arm][panel]
                require(all(published[k] == n for k, n in totals.items()), "Historical count disagreement")
                counts[arm][panel] = dict(scheduled=len(rows), **totals)
            if not older:
                pairs[arm] = paired_counts(records, pages, arm)
                for a, b in zip(pairs[arm]["families"], assessment["pairs"][arm]["cases"], strict=True):
                    require(
                        a["index"] == b["index"]
                        and a["changed_png"] == b["changed_png"]
                        and a["both_complete"] == b["both_complete"]
                        and a["both_preserved"] == b["both_statements"],
                        "Historical paired-result disagreement",
                    )
        report[study] = dict(
            outputs=len(records) * len(arms),
            distinct_verdicts=len(votes),
            original_grades_sha256=grade_files,
            counts=counts,
            pairs=pairs,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=WORK / "dictionary-transfer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("historical-check")
    commands.add_parser("form")
    commands.add_parser("freeze").add_argument("completed_form", type=Path)
    commands.add_parser("score").add_argument("frozen_sha256")
    args = parser.parse_args()
    if args.command == "historical-check":
        print(json.dumps(historical_check(), indent=2))
    elif args.command == "form":
        print(prepare(args.packet))
    elif args.command == "freeze":
        print(freeze(args.packet, args.completed_form))
    else:
        print(score(args.packet, args.frozen_sha256))


if __name__ == "__main__":
    main()
