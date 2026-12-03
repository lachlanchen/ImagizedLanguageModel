"""Recount a frozen neural span writer on a specified block of the development manifest."""

import argparse
from collections import Counter
from itertools import islice
from contextlib import ExitStack
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts import score_standalone_sentence as base


def manifest_block(records, start, count):
    base.require(
        start >= 0 and count > 0, "Expected nonnegative start and positive count"
    )
    return list(islice(records, start, start + count))


def motor_witness(fields, target):
    """Try every equal-prefix boundary, including alternative alignments of repeated words.

    At a fixed boundary the longest compatible equal suffix gives the shortest
    required copy. Any longer legal copy there contains this run as a prefix.
    """
    sentence = fields["sentence"]
    if sentence == target:
        return {"keep": True}
    limit = min(len(sentence), len(target))
    prefix = suffix = 0
    while prefix < limit and sentence[prefix] == target[prefix]:
        prefix += 1
    while suffix < limit and sentence[-1 - suffix] == target[-1 - suffix]:
        suffix += 1
    for lo in range(prefix, -1, -1):
        keep_right = min(suffix, limit - lo)
        end = len(sentence) - keep_right
        needed = target[lo : len(target) - keep_right]
        if not needed:
            return {"remove": [lo, end], "copy": None}
        for field, words in fields.items():
            for start in range(len(words) - len(needed) + 1):
                if words[start : start + len(needed)] == needed:
                    return {
                        "remove": [lo, end],
                        "copy": [field, start, start + len(needed)],
                    }
    return None


def verified_pages(cases, panel, archive, neural):
    ids = [row["id"] for row in panel]
    base.require(
        [row["id"] for row in cases] == ids and len(set(ids)) == len(ids),
        "Incorrect source IDs or order in manifest block",
    )
    fields = {}
    members = set()

    def image(name, sha, expected):
        base.require(
            name == expected and name not in members, f"Unexpected image: {name}"
        )
        members.add(name)
        raw = archive.read(name)
        base.require(base.digest(raw) == sha, f"Wrong PNG hash: {name}")
        return raw

    for i, (case, src) in enumerate(zip(cases, panel, strict=True)):
        ident = case["id"]
        if case["status"] != "ok":
            base.require(
                case["status"] == "unrenderable"
                and case.get("reason")
                and not case.get("arms"),
                f"Unexplained missing output: {ident}",
            )
            continue
        raw = image(case["source"], case["source_sha256"], f"{i:03d}/source.png")
        regions = base.decode_png(raw, page=True)
        page = dict(zip(base.FIELDS, regions, strict=True))
        base.require(
            page["sentence"]
            and regions == [base.text_keys(t) for t in base.input_fields(src)],
            f"Wrong source fields: {ident}",
        )
        fields[ident] = page
        base.require(set(case["arms"]) == set(base.ARMS), f"Incomplete arms: {ident}")
        for arm in base.ARMS:
            info = case["arms"][arm]
            actual = base.decode_png(
                image(info["image"], info["sha256"], f"{i:03d}/{arm}.png")
            )
            base.require(
                actual == info["sequence"], f"Wrong {arm} output pixels: {ident}"
            )
            if arm == "identity":
                base.require(actual == page["sentence"], f"Incorrect copy: {ident}")
    base.require(
        set(archive.namelist()) == members and len(archive.namelist()) == len(members),
        "Unaccounted or repeated PNGs",
    )
    for i, case in enumerate(cases):
        if case["status"] != "ok":
            continue
        ident = case["id"]
        j = next(
            (
                j
                for step in range(1, len(ids))
                if cases[j := (i + step) % len(ids)]["status"] == "ok"
                and panel[j]["article_url"] != panel[i]["article_url"]
            ),
            None,
        )
        base.require(
            j is not None and case["donor_id"] == ids[j], f"Wrong cyclic donor: {ident}"
        )
        page = fields[ident]
        swapped = fields[ids[j]] | {"sentence": page["sentence"]}
        for arm, ctx, key in (
            ("trained", page, "reachable"),
            ("exchanged", swapped, "exchanged_reachable"),
        ):
            hashes = case[key]
            surfaces = case[
                "candidates" if arm == "trained" else "exchanged_candidates"
            ]
            base.require(
                isinstance(surfaces, list)
                and all(
                    isinstance(seq, list)
                    and all(
                        isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h)
                        for h in seq
                    )
                    for seq in surfaces
                )
                and hashes == sorted(base.sequence_digest(seq) for seq in surfaces)
                and len(set(hashes)) == len(hashes),
                f"Invalid {arm} candidate hashes: {ident}",
            )
            output = case["arms"][arm]["sequence"]
            base.require(
                base.sequence_digest(output) in hashes
                and base.sequence_digest(page["sentence"]) in hashes,
                f"Candidate list omits the chosen output or keep: {ident}/{arm}",
            )
            if neural:
                base.require(
                    len(surfaces) <= 19
                    and all(motor_witness(ctx, seq) is not None for seq in surfaces),
                    f"Illegal neural shortlist: {ident}/{arm}",
                )
    return fields


def score_block(
    cases,
    old_cases,
    sources,
    references,
    archive,
    old_archive,
    exchanged_archive,
    start,
    count,
):
    """Authenticate every case and donor before opening the reference iterator."""
    panel = manifest_block(sources, start, count)
    base.require(
        len(panel) == count, "Development manifest does not contain the requested block"
    )
    fields = verified_pages(cases, panel, archive, neural=True)
    verified_pages(old_cases, panel, old_archive, neural=False)
    exchange_members = []
    for i, (case, old) in enumerate(zip(cases, old_cases, strict=True)):
        base.require(
            all(
                case.get(k) == old.get(k)
                for k in (
                    "status",
                    "reason",
                    "source_sha256",
                    "donor_id",
                    "exchanged_source",
                    "exchanged_source_sha256",
                )
            ),
            f"Unmatched source, status or donor: {case['id']}",
        )
        if case["status"] == "ok":
            member = case["exchanged_source"]
            base.require(member == f"{i:03d}/source.png", "Wrong exchanged PNG path")
            exchange_members.append(member)
            blob = exchanged_archive.read(member)
            swapped = fields[case["donor_id"]] | {
                "sentence": fields[case["id"]]["sentence"]
            }
            base.require(
                base.digest(blob) == case["exchanged_source_sha256"]
                and base.decode_png(blob, page=True)
                == [swapped[k] for k in base.FIELDS],
                f"Wrong exchanged page: {case['id']}",
            )
    base.require(
        sorted(exchanged_archive.namelist()) == sorted(exchange_members),
        "Unaccounted or repeated exchanged PNGs",
    )
    refs = manifest_block(references(), start, count)
    base.require(
        [r["id"] for r in refs] == [s["id"] for s in panel],
        "Incorrect reference block or order",
    )
    rows = []
    for i, (case, old, src, ref) in enumerate(
        zip(cases, old_cases, panel, refs, strict=True)
    ):
        row = base.score_case(case, src, ref)
        old_score = base.score_case(old, src, ref)
        row["manifest_index"] = start + i
        row["old_status"] = old["status"]
        row["old_reason"] = old.get("reason")
        row["old_source_sha256"] = old.get("source_sha256")
        row["old_donor_id"] = old.get("donor_id")
        row["exchanged_source_sha256"] = case.get("exchanged_source_sha256")
        row["exact"]["old"] = old_score["exact"]["trained"]
        for key in ("output_sha256", "sequence_sha256"):
            row[key]["old"] = old_score[key].get("trained")
        row["changed_from_copy"] = {}
        for arm in ARMS:
            source_arm = old_score if arm == "old" else row
            output = source_arm["sequence_sha256"].get(
                "trained" if arm == "old" else arm
            )
            row["changed_from_copy"][arm] = (
                output != source_arm["sequence_sha256"]["identity"] if output else None
            )
        for target, old_target in zip(
            row["targets"], old_score["targets"], strict=True
        ):
            j = target["index"]
            target["shortlisted"] = target.pop("reachable")
            if target["exact"] is not None:
                target["exact"]["old"] = old_target["exact"]["trained"]
            witness = None
            measured = case["id"] in fields and target["sequence_sha256"] is not None
            if measured:
                words = base.text_keys(ref["targets"][j])
                base.require(
                    base.sequence_digest(words) == target["sequence_sha256"],
                    "Target drift",
                )
                witness = motor_witness(fields[case["id"]], words)
            target["motor_witness"] = witness
            target["motor_reachable"] = witness is not None if measured else None
            base.require(
                not target["shortlisted"] or witness is not None,
                f"Shortlisted reference outside the full motor: {case['id']}",
            )
        for vote in row["annotations"]:
            vote["shortlisted"] = vote.pop("reachable")
            j = vote["target_index"]
            vote["motor_reachable"] = (
                row["targets"][j]["motor_reachable"] if j is not None else None
            )
            if j is not None:
                vote["exact"] = row["targets"][j]["exact"]
        row["shortlist_count"] = row.pop("candidate_count")
        row["shortlist_sha256"] = row.pop("candidate_set_sha256")
        row["shortlisted"] = row.pop("reachable")
        row["motor_reachable"] = any(t["motor_reachable"] for t in row["targets"])
        if row["stage"] == "trained_exact":
            row["stage"] = "exact"
        elif row["stage"] == "reachable_missed":
            row["stage"] = "ranking_missed"
        elif row["stage"] == "unreachable":
            row["stage"] = (
                "shortlist_missed" if row["motor_reachable"] else "motor_unreachable"
            )
        rows.append(row)
    return rows, refs


ARMS = (*base.ARMS, "old")


def summarize(rows):
    exact = {arm: sum(r["exact"][arm] for r in rows) for arm in ARMS}
    transitions = {}
    for arm in ARMS[1:]:
        gains = [r["id"] for r in rows if r["exact"]["trained"] and not r["exact"][arm]]
        losses = [
            r["id"] for r in rows if r["exact"][arm] and not r["exact"]["trained"]
        ]
        both = exact["trained"] - len(gains)
        transitions[arm] = dict(
            both=both,
            neither=len(rows) - both - len(gains) - len(losses),
            gains=len(gains),
            losses=len(losses),
            net=len(gains) - len(losses),
            gain_ids=gains,
            loss_ids=losses,
        )
    votes = [v for row in rows for v in row["annotations"]]
    return dict(
        pages=len(rows),
        rendered=sum(r["status"] == "ok" for r in rows),
        old_rendered=sum(r["old_status"] == "ok" for r in rows),
        feasible=sum(r["feasible"] for r in rows),
        accepts_identity=sum(r["accepts_identity"] is True for r in rows),
        full_motor_ceiling=sum(r["motor_reachable"] for r in rows),
        shortlist_ceiling=sum(r["shortlisted"] for r in rows),
        stages=dict(Counter(r["stage"] for r in rows)),
        exact=exact,
        outputs_changed_from_copy={
            a: sum(r["changed_from_copy"][a] is True for r in rows) for a in ARMS
        },
        trained_vs=transitions,
        votes_by_category=dict(Counter(v["category"] for v in votes)),
        exact_votes={
            a: sum(1 for v in votes if v["exact"] and v["exact"][a]) for a in ARMS
        },
    )


def load_freeze(expected, work, model, protocol, builder):
    raw = (work / "emissions.json").read_bytes()
    base.require(
        base.digest(raw) == expected, f"Frozen emissions hash mismatch: {work}"
    )
    freeze = json.loads(raw)
    bindings = {
        "pixels_sha256": work / "pixels.zip",
        "weights_sha256": model,
        "protocol_sha256": protocol,
        "source_builder_sha256": builder,
    }
    for key, path in bindings.items():
        base.require(
            base.file_digest(path) == freeze[key],
            f"Freeze binding mismatch: {work}/{key}",
        )
    return freeze


def save_scores(
    expected,
    *,
    old_emissions_sha256,
    work,
    model,
    old_work,
    old_model,
    protocol,
    public,
    start,
    count,
):
    from scripts.etym import prepare_decontext as data

    builder = Path(data.__file__)
    neural = load_freeze(expected, work, model, protocol, builder)
    old = load_freeze(old_emissions_sha256, old_work, old_model, protocol, builder)
    exchange_path = work.parent / "exchanged_inputs.zip"
    exchange_hash = base.file_digest(exchange_path)
    seal_raw = (work.parent / "freeze.json").read_bytes()
    seal = json.loads(seal_raw)
    sealed_files = {
        "neural/emissions.json": expected,
        "old/emissions.json": old_emissions_sha256,
        "neural/pixels.zip": neural["pixels_sha256"],
        "old/pixels.zip": old["pixels_sha256"],
        "exchanged_inputs.zip": exchange_hash,
    }
    base.require(
        all(seal["files"].get(k) == v for k, v in sealed_files.items())
        and seal["protocol_sha256"] == neural["protocol_sha256"]
        and seal["weights_sha256"] == neural["weights_sha256"],
        "Mismatched joint freeze",
    )
    for name, freeze in (("neural", neural), ("old", old)):
        base.require(
            freeze["writer"] == name
            and freeze["development_start"] == start
            and freeze["development_count"] == count,
            f"Incorrect registered arm or block: {name}",
        )
        base.require(
            freeze["exchanged_inputs_sha256"] == exchange_hash,
            "Wrong exchanged archive",
        )
    manifest = dict(split="dev", start=start, count=count)
    bindings = dict(
        neural_emissions_sha256=expected,
        old_emissions_sha256=old_emissions_sha256,
        protocol_sha256=neural["protocol_sha256"],
        manifest=manifest,
    )
    previous = public / "score.json"
    if previous.exists():
        stored = json.loads(previous.read_bytes())
        base.require(
            all(stored.get(k) == v for k, v in bindings.items()),
            "Destination belongs to a different freeze or manifest block",
        )
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(work / "pixels.zip"))
        old_archive = stack.enter_context(ZipFile(old_work / "pixels.zip"))
        exchanged_archive = stack.enter_context(ZipFile(exchange_path))
        rows, refs = score_block(
            neural["cases"],
            old["cases"],
            data.inputs("dev"),
            lambda: data.references("dev"),
            archive,
            old_archive,
            exchanged_archive,
            start,
            count,
        )
        public.mkdir(parents=True, exist_ok=True)
        stage = Path(stack.enter_context(TemporaryDirectory(dir=public)))
        specimens = base.make_specimens(
            stage / "specimens.zip", rows, neural["cases"], refs, archive
        )
        for specimen in specimens.values():
            specimen["manifest_index"] = start + specimen["panel_index"]
        all_rows = summarize(rows)
        net = {arm: pair["net"] for arm, pair in all_rows["trained_vs"].items()}
        gate = dict(
            registered_block=(start, count) == (256, 256),
            ten_net_over_old=net["old"] >= 10,
            five_net_over_exchanged=net["exchanged"] >= 5,
            positive_net_over_copy=net["identity"] > 0,
        )
        result = dict(
            **bindings,
            joint_freeze_sha256=base.digest(seal_raw),
            neural_weights_sha256=neural["weights_sha256"],
            old_weights_sha256=old["weights_sha256"],
            neural_pixels_sha256=neural["pixels_sha256"],
            old_pixels_sha256=old["pixels_sha256"],
            exchanged_inputs_sha256=exchange_hash,
            source_builder_sha256=neural["source_builder_sha256"],
            reference_bank_sha256=base.file_digest(
                data.WORK / "dev.references.jsonl.gz"
            ),
            scorer_sha256=base.file_digest(Path(__file__)),
            shared_scorer_sha256=base.file_digest(Path(base.__file__)),
            specimens=specimens,
            summary=all_rows,
            change_required=summarize([r for r in rows if r["all_feasible_change"]]),
            gate=gate,
            qualifies=all(gate.values()),
            cases=rows,
        )
        if specimens:
            result["specimens_sha256"] = base.file_digest(stage / "specimens.zip")
        (stage / "score.json").write_text(json.dumps(result, indent=2) + "\n")
        if specimens:
            (stage / "specimens.zip").replace(public / "specimens.zip")
        (stage / "score.json").replace(previous)
    print(json.dumps(result["summary"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--emissions-sha256", required=True, help="Authenticated neural freeze"
    )
    p.add_argument(
        "--old-emissions-sha256",
        required=True,
        help="Authenticated matched prior editor freeze",
    )
    defaults = {
        "work": "artifacts/context_span_writer/neural",
        "old-work": "artifacts/context_span_writer/old",
        "model": "models/context_span_writer/model.safetensors",
        "old-model": "models/standalone_reviewed_sentence/editor.joblib",
        "protocol": "references/visual_context_span_writer_protocol.md",
        "public": "references/evidence/context_span_writer",
    }
    for flag, path in defaults.items():
        p.add_argument("--" + flag, type=Path, default=base.ROOT / path)
    p.add_argument(
        "--start",
        type=int,
        default=256,
        help="Zero-based development manifest position",
    )
    p.add_argument(
        "--count",
        type=int,
        default=256,
        help="Number of manifest rows, including failures",
    )
    args = vars(p.parse_args())
    save_scores(args.pop("emissions_sha256"), **args)


if __name__ == "__main__":
    main()
