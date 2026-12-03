"""Independently verify and score a frozen pictured edit-utility assessment."""

import argparse
from collections import Counter
import gzip
from io import BytesIO
from itertools import islice
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts import score_standalone_sentence as base
from scripts.score_decontext_span_writer import motor_witness

ROOT = base.ROOT
WORK = ROOT / "artifacts/edit_utility"
PUBLIC = ROOT / "references/evidence/edit_utility"
PROTOCOL = ROOT / "references/visual_edit_utility_protocol.md"
ARMS = ("full", "restricted", "pointer", "identity", "old", "exchanged")
ROSTER_FIELDS = (
    "id",
    "component",
    "article_sha256",
    "paragraph_sha256",
    "sentence_sha256",
)
require = base.require


def select_manifest(rows, earlier=512, fresh=256):
    iterator = enumerate(rows)
    prior = list(islice(iterator, earlier))
    require(len(prior) == earlier, "Truncated calibration manifest")
    old = {r["component"] for _, r in prior}
    seen = old.copy()
    skips = Counter()
    selected = []
    for i, row in iterator:
        if row["component"] in seen:
            skips[
                "calibration_component"
                if row["component"] in old
                else "repeated_fresh_component"
            ] += 1
            continue
        seen.add(row["component"])
        selected.append((i, row))
        if len(selected) == fresh:
            break
    require(len(selected) == fresh, "Truncated fresh source cohort")
    groups = [
        [dict(manifest_index=i, **{k: r[k] for k in ROSTER_FIELDS}) for i, r in cohort]
        for cohort in (prior, selected)
    ]
    ids = [r["id"] for group in groups for r in group]
    require(len(set(ids)) == len(ids), "Repeated calibration or selected source ID")
    prior_titles, fresh_titles = [{r["article_sha256"] for r in g} for g in groups]
    require(
        len(fresh_titles) == fresh and fresh_titles.isdisjoint(prior_titles),
        "Repeated title across chosen articles or calibration",
    )
    return dict(
        calibration=groups[0],
        fresh=groups[1],
        calibration_components=len(old),
        fresh_components=len(seen) - len(old),
        skipped_after_calibration=dict(skips),
        fresh_id_sha256=base.digest("\n".join(r["id"] for r in groups[1]).encode()),
    )


def ordered_records(records, cohort):
    """Collect only the selected manifest positions, checking each ID."""
    wanted = {r["manifest_index"]: r["id"] for r in cohort}
    result = []
    for i, r in enumerate(islice(records, max(wanted) + 1)):
        if i in wanted:
            require(r["id"] == wanted[i], f"Misaligned source/reference store at {i}")
            result.append(r)
    require(len(result) == len(cohort), "Missing selected source/reference rows")
    return result


def check_decisions(proposal, fields):
    candidates = proposal["candidates"]
    scores = proposal["utility"]
    logp = proposal["logp"]
    require(
        0 < len(candidates) <= 19 and len(scores) == len(logp) == len(candidates),
        "Wrong shortlist or score count",
    )
    require(
        candidates[0] == fields["sentence"]
        and len(set(map(tuple, candidates))) == len(candidates),
        "Keep must lead a distinct ordered shortlist",
    )
    require(
        proposal["sequence_sha256"] == [base.sequence_digest(c) for c in candidates]
        and all(motor_witness(fields, c) is not None for c in candidates),
        "Candidate hash or motor alignment mismatch",
    )
    require(
        all(type(x) in (float, int) and math.isfinite(x) for x in scores + logp),
        "Nonfinite score",
    )
    require(scores[0] == 0, "Keep utility must be zero")
    pointer = max(range(len(logp)), key=logp.__getitem__)
    full = max(range(1, len(scores)), key=scores.__getitem__, default=0)
    full = full if full and scores[full] > 0 else 0
    restricted = pointer if pointer and scores[pointer] > 0 else 0
    expected = dict(pointer_index=pointer, full_index=full, restricted_index=restricted)
    require(
        all(
            isinstance(proposal[k], int)
            and not isinstance(proposal[k], bool)
            and proposal[k] == v
            for k, v in expected.items()
        ),
        "Recorded pointer or learned decision disagrees with ordered scores",
    )
    return {k.removesuffix("_index"): candidates[v] for k, v in expected.items()}


def verify(cases, cohort, sources, archive):
    from scripts.etym.prepare_decontext import title_key

    require(
        [r["id"] for r in cases] == [r["id"] for r in cohort],
        "Incorrect case count or source order",
    )
    require(len({r["id"] for r in cases}) == len(cases), "Duplicate assessed ID")
    members = set()

    def read(name, checksum, expected, *, page=False):
        require(
            name == expected and name not in members, f"Incorrect/reused PNG: {name}"
        )
        members.add(name)
        raw = archive.read(name)
        require(base.digest(raw) == checksum, f"Wrong PNG hash: {name}")
        return base.decode_png(raw, page=page)

    pages, outputs = {}, {}
    for i, (c, r, s) in enumerate(zip(cases, cohort, sources, strict=True)):
        ident = c["id"]
        require(
            ident == s["id"]
            and all(c[k] == r[k] for k in ("component", "manifest_index")),
            f"Wrong source metadata: {ident}",
        )
        for field, value in (
            ("article", title_key(s["title"])),
            ("paragraph", s["paragraph"]),
            ("sentence", s["sentence"]),
        ):
            require(
                base.digest(value.encode()) == r[field + "_sha256"],
                f"Wrong manifest {field}: {ident}",
            )
        if c["status"] != "ok":
            require(
                c["status"] == "unrenderable" and c.get("reason") and not c.get("arms"),
                f"Unexplained missing case: {ident}",
            )
            try:
                regions = [base.text_keys(t) for t in base.input_fields(s)]
            except ValueError:
                continue
            require(not regions[3], f"Renderable source marked missing: {ident}")
            continue
        regions = read(
            c["source"], c["source_sha256"], f"{i:03d}/source.png", page=True
        )
        require(
            regions == [base.text_keys(t) for t in base.input_fields(s)]
            and bool(regions[3]),
            f"Wrong original page: {ident}",
        )
        pages[ident] = dict(zip(base.FIELDS, regions, strict=True))
        require(set(c["arms"]) == set(ARMS), f"Missing arm: {ident}")
        outputs[ident] = {}
        for arm, record in c["arms"].items():
            actual = read(record["image"], record["sha256"], f"{i:03d}/{arm}.png")
            require(actual == record["sequence"], f"Wrong {arm} output: {ident}")
            outputs[ident][arm] = actual
    for i, c in enumerate(cases):
        if c["status"] != "ok":
            continue
        ident = c["id"]
        page = pages[ident]
        j = next(
            (
                j
                for step in range(1, len(cases))
                if cases[j := (i + step) % len(cases)]["id"] in pages
                and cases[j]["component"] != c["component"]
            ),
            None,
        )
        require(
            j is not None and c["donor_id"] == cases[j]["id"],
            f"Incorrect cyclic donor: {ident}",
        )
        context = pages[c["donor_id"]] | {"sentence": page["sentence"]}
        regions = read(
            c["exchanged_source"],
            c["exchanged_source_sha256"],
            f"{i:03d}/exchanged_source.png",
            page=True,
        )
        require(
            regions == [context[k] for k in base.FIELDS],
            f"Wrong exchanged context: {ident}",
        )
        selected = check_decisions(c["proposals"]["original"], page)
        swapped = check_decisions(c["proposals"]["exchanged"], context)
        for arm, expected in (
            selected | {"identity": page["sentence"], "exchanged": swapped["full"]}
        ).items():
            require(
                expected == outputs[ident][arm],
                f"Decision differs from {arm} PNG: {ident}",
            )
    require(
        len(members) == len(archive.namelist()) and members == set(archive.namelist()),
        "Duplicate or unaccounted PNG members",
    )


def score_case(case, source, refs):
    original = case.get("proposals", {}).get("original", {})
    # Reuse the registered reference renderer and annotation accounting.
    normalized = dict(
        case,
        arms={
            key: case["arms"][arm]
            for key, arm in (
                ("trained", "full"),
                ("identity", "identity"),
                ("exchanged", "exchanged"),
            )
            if case["status"] == "ok"
        },
        reachable=original.get("sequence_sha256", []),
    )
    human = base.score_case(normalized, source, refs)
    arms = case.get("arms", {})
    hashes = {k: base.sequence_digest(r["sequence"]) for k, r in arms.items()}
    for target in human["targets"]:
        h = target["sequence_sha256"]
        target["exact"] = (
            {k: h == hashes.get(k) for k in ARMS} if h is not None else None
        )
        target["shortlisted"] = target.pop("reachable")
    for vote in human["annotations"]:
        i = vote["target_index"]
        vote.pop("reachable")
        vote["shortlisted"] = (
            human["targets"][i]["shortlisted"] if i is not None else None
        )
        vote["exact"] = human["targets"][i]["exact"] if i is not None else None
    exact = {
        k: any(t["exact"] and t["exact"][k] for t in human["targets"]) for k in ARMS
    }
    changed = {
        k: hashes[k] != hashes["identity"] if k in hashes else None for k in ARMS
    }
    short = any(t["shortlisted"] for t in human["targets"])
    return dict(
        id=case["id"],
        component=case["component"],
        manifest_index=case["manifest_index"],
        status=case["status"],
        reason=case.get("reason"),
        donor_id=case.get("donor_id"),
        source_sha256=case.get("source_sha256"),
        exchanged_source_sha256=case.get("exchanged_source_sha256"),
        output_sha256={k: v["sha256"] for k, v in arms.items()},
        sequence_sha256=hashes,
        exact=exact,
        changed=changed,
        feasible=human["feasible"],
        accepts_identity=human["accepts_identity"],
        all_feasible_change=human["all_feasible_change"],
        shortlisted=short,
        candidate_count=len(original.get("candidates", [])),
        targets=human["targets"],
        annotations=human["annotations"],
    )


def summarize(rows):
    votes = [v for r in rows for v in r["annotations"]]
    exact = {k: sum(r["exact"][k] for r in rows) for k in ARMS}
    paired = {}
    for k in ARMS[1:]:
        gains = [r["id"] for r in rows if r["exact"]["full"] and not r["exact"][k]]
        losses = [r["id"] for r in rows if r["exact"][k] and not r["exact"]["full"]]
        both = exact["full"] - len(gains)
        paired[k] = dict(
            both=both,
            gain_ids=gains,
            loss_ids=losses,
            gains=len(gains),
            losses=len(losses),
            neither=len(rows) - both - len(gains) - len(losses),
            net=len(gains) - len(losses),
        )
    return dict(
        pages=len(rows),
        rendered=sum(r["status"] == "ok" for r in rows),
        feasible=sum(r["feasible"] for r in rows),
        accepts_identity=sum(r["accepts_identity"] is True for r in rows),
        exact=exact,
        edits={k: sum(r["changed"][k] is True for r in rows) for k in ARMS},
        prior_writer_union=sum(
            r["exact"]["pointer"] or r["exact"]["old"] for r in rows
        ),
        prior_writers_and_copy_union=sum(
            any(r["exact"][k] for k in ("pointer", "old", "identity")) for r in rows
        ),
        full_exact_outside_prior_writers_and_copy=sum(
            r["exact"]["full"]
            and not any(r["exact"][k] for k in ("pointer", "old", "identity"))
            for r in rows
        ),
        pointer_and_copy_union=sum(
            r["exact"]["pointer"] or r["exact"]["identity"] for r in rows
        ),
        shortlist_ceiling=sum(r["shortlisted"] for r in rows),
        full_vs=paired,
        full_restricted_differ=sum(
            r["status"] == "ok"
            and r["sequence_sha256"]["full"] != r["sequence_sha256"]["restricted"]
            for r in rows
        ),
        declined_required_edits=sum(
            r["all_feasible_change"] and r["changed"]["full"] is False for r in rows
        ),
        declined_required_with_reference_on_shortlist=sum(
            r["all_feasible_change"]
            and r["shortlisted"]
            and r["changed"]["full"] is False
            for r in rows
        ),
        votes_by_category=dict(Counter(v["category"] for v in votes)),
        exact_votes={
            k: sum(bool(v["exact"] and v["exact"][k]) for v in votes) for k in ARMS
        },
    )


def decision(summary, unique_count):
    pairs = summary["full_vs"]
    wins, losses = pairs["identity"]["gains"], pairs["identity"]["losses"]
    n = wins + losses
    favorable = sum(math.comb(n, k) for k in range(wins, n + 1))
    denom = 2**n
    criteria = dict(
        full_unique_panel=summary["pages"] == unique_count == 256,
        positive_vs_copy=pairs["identity"]["net"] > 0,
        positive_vs_pointer=pairs["pointer"]["net"] > 0,
        positive_vs_old=pairs["old"]["net"] > 0,
        five_net_vs_exchanged=pairs["exchanged"]["net"] >= 5,
        sign_test_at_most_005=20 * favorable <= denom,
    )
    return dict(
        criteria=criteria,
        qualifies=all(criteria.values()),
        one_sided_sign_test=dict(
            wins=wins,
            losses=losses,
            discordant=n,
            numerator=favorable,
            denominator=denom,
            p=favorable / denom,
        ),
    )


def sample_cases(rows):
    """Pick by ascending registered order; categories can identify the same item."""
    available = [(i, r) for i, r in enumerate(rows) if r["status"] == "ok"]
    selections = {}

    def first(key, predicate):
        for i, r in available:
            if predicate(r):
                selections[key] = i
                return True
        return False

    first("gain", lambda r: r["exact"]["full"] and not r["exact"]["identity"])
    first("loss", lambda r: not r["exact"]["full"] and r["exact"]["identity"])
    first(
        "intervention",
        lambda r: r["sequence_sha256"]["full"] != r["sequence_sha256"]["restricted"],
    )
    first(
        "pointer_intervention",
        lambda r: r["sequence_sha256"]["full"] != r["sequence_sha256"]["pointer"],
    )
    if not ("gain" in selections and "loss" in selections):
        if not first("altered_full", lambda r: r["changed"]["full"]):
            first(
                "altered_comparator", lambda r: any(r["changed"][k] for k in ARMS[1:])
            )
    return selections


def specimens(path, rows, cases, refs, archive):
    from scripts.natural_reason_data import runs
    from ilm.visual_lm.natural_reason import picture

    chosen = sample_cases(rows)
    if not chosen:
        return {}
    receipt = {}
    by_id = {c["id"]: c for c in cases}
    with ZipFile(path, "w") as out:
        for i in dict.fromkeys(chosen.values()):
            c = cases[i]
            prefix = next(k for k, j in chosen.items() if j == i)
            images = {k: archive.read(c[k]) for k in ("source", "exchanged_source")}
            images["donor_source"] = archive.read(by_id[c["donor_id"]]["source"])
            images.update({k: archive.read(c["arms"][k]["image"]) for k in ARMS})
            for target in rows[i]["targets"]:
                j = target["index"]
                if target["sequence_sha256"] is None:
                    continue
                buf = BytesIO()
                picture(runs(refs[i]["targets"][j])).save(buf, format="PNG")
                raw = buf.getvalue()
                require(
                    base.sequence_digest(base.decode_png(raw))
                    == target["sequence_sha256"],
                    "Wrong human specimen",
                )
                images[f"human/reference-{j:03d}"] = raw
            hashes = {}
            for key, raw in images.items():
                member = f"{prefix}/{key}.png"
                out.writestr(ZipInfo(member), raw, compress_type=ZIP_DEFLATED)
                hashes[member] = base.digest(raw)
            item = dict(
                id=c["id"],
                component=c["component"],
                manifest_index=c["manifest_index"],
                panel_index=i,
                donor_id=c["donor_id"],
                files_sha256=hashes,
            )
            for k, j in chosen.items():
                if j == i:
                    receipt[k] = item
    return receipt


def run(expected):
    from scripts.etym import prepare_decontext as data

    seal_blob = (WORK / "freeze.json").read_bytes()
    require(base.digest(seal_blob) == expected, "Joint freeze SHA-256 mismatch")
    seal = json.loads(seal_blob)
    for name in ("emissions.json", "pixels.zip", "fit.json", "replay.json"):
        require(
            base.file_digest(WORK / name) == seal["files"][name],
            f"Changed frozen {name}",
        )
    emission = json.loads((WORK / "emissions.json").read_bytes())
    roster = PUBLIC / "roster.json"
    manifest = data.PUBLIC / "dev.manifest.jsonl.gz"
    bound = {
        "roster_sha256": roster,
        "protocol_sha256": PROTOCOL,
        "weights_sha256": ROOT / "models/edit_utility/model.npz",
        "pointer_weights_sha256": ROOT / "models/context_span_writer/model.safetensors",
        "old_weights_sha256": ROOT
        / "models/standalone_reviewed_sentence/editor.joblib",
        "source_builder_sha256": Path(data.__file__),
        "runner_sha256": ROOT / "scripts/train_edit_utility.py",
        "model_code_sha256": ROOT / "ilm/visual_lm/edit_utility.py",
        "cli_sha256": ROOT / "scripts/write_edit_utility.py",
        "dev_manifest_sha256": manifest,
    }
    for k, path in bound.items():
        require(
            base.file_digest(path) == seal[k] == emission[k],
            f"Freeze binding mismatch: {k}",
        )
    require(
        seal["roster_sha256"]
        == "b633ea912433e4efa8e82862655e683fa0cb5181fced7b856d8e527e675d6ba6",
        "Roster differs from pre-fit registration",
    )
    require(
        emission["pixels_sha256"] == seal["files"]["pixels.zip"],
        "Different emissions PNG archive",
    )
    with gzip.open(manifest, "rb") as stream:
        recomputed = select_manifest(map(json.loads, stream))
    registered = json.loads(roster.read_bytes())
    require(
        all(registered[k] == v for k, v in recomputed.items()),
        "Manifest selection differs from the sealed roster",
    )
    require(
        registered["protocol_sha256"] == seal["protocol_sha256"]
        and registered["manifest_sha256"] == seal["dev_manifest_sha256"],
        "Wrong roster bindings",
    )
    fresh = recomputed["fresh"]
    cases = emission["cases"]
    sources = ordered_records(data.inputs("dev"), fresh)
    output = PUBLIC / "score.json"
    if output.exists():
        require(
            json.loads(output.read_bytes())["freeze_sha256"] == expected,
            "Score belongs to another freeze",
        )
    with ZipFile(WORK / "pixels.zip") as archive, TemporaryDirectory(dir=PUBLIC) as tmp:
        verify(cases, fresh, sources, archive)
        # The reference store is first opened after every source, candidate decision and PNG check.
        refs = ordered_records(data.references("dev"), fresh)
        rows = [
            score_case(c, s, r) for c, s, r in zip(cases, sources, refs, strict=True)
        ]
        stage = Path(tmp)
        examples = specimens(stage / "specimens.zip", rows, cases, refs, archive)
        all_rows = summarize(rows)
        result = dict(
            freeze_sha256=expected,
            bindings={k: seal[k] for k in bound},
            files_sha256=seal["files"],
            scorer_sha256=base.file_digest(Path(__file__)),
            reference_bank_sha256=base.file_digest(
                data.WORK / "dev.references.jsonl.gz"
            ),
            selection={
                k: v for k, v in recomputed.items() if k not in ("calibration", "fresh")
            },
            summary=all_rows,
            change_required=summarize([r for r in rows if r["all_feasible_change"]]),
            full_differs_from_pointer=summarize(
                [
                    r
                    for r in rows
                    if r["status"] == "ok"
                    and r["sequence_sha256"]["full"] != r["sequence_sha256"]["pointer"]
                ]
            ),
            full_differs_from_restricted=summarize(
                [
                    r
                    for r in rows
                    if r["status"] == "ok"
                    and r["sequence_sha256"]["full"]
                    != r["sequence_sha256"]["restricted"]
                ]
            ),
            decision=decision(all_rows, len({r["component"] for r in rows})),
            specimens=examples,
            cases=rows,
        )
        if examples:
            result["specimens_sha256"] = base.file_digest(stage / "specimens.zip")
        (stage / "score.json").write_text(json.dumps(result, indent=2) + "\n")
        if examples:
            (stage / "specimens.zip").replace(PUBLIC / "specimens.zip")
        (stage / "score.json").replace(output)
    print(
        json.dumps(
            {"exact": all_rows["exact"], "decision": result["decision"]}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze-sha256",
        required=True,
        help="Independent SHA-256 of the complete freeze.json",
    )
    run(parser.parse_args().freeze_sha256)
