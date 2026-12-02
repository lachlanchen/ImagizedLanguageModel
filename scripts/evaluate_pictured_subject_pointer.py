"""Freeze source-only selection, seal raster predictions, then score optical references."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import resource
import string
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (min(x for x in (soft, hard, 6 << 30) if x >= 0), hard))

from scripts import evaluate_visual_clause_split as prior
from scripts.evaluate_visual_clause_split import (
    ASSET,
    CELL,
    INPUTS,
    ROOT,
    TUNE,
    VALID,
    Pictures,
    Readback,
    as_png,
    check,
    digest,
    file_hash,
    grouped_picture,
    groups_from_png,
    load,
    normalized,
    picture,
    raster,
    reference_groups,
    reference_support,
    source_rows,
    tokens,
    word,
    write_json,
)

NAME = "pictured_subject_pointer"
WORK = ROOT / "artifacts" / NAME / "eval"
EVIDENCE = ROOT / "references/evidence" / NAME
MODEL = ROOT / "models" / NAME
PROTOCOL = ROOT / "references/pictured_subject_pointer_protocol.md"
PROTOCOL_SHA = "334b467efeb69c109c2a937328fa7a0eb1504c6d0ad4d613cf2f07d64606cd33"
OLD_SHA = "16d5c258e748549804ced5c2552332968f8508919a8ba73afd6aa9403a4fb6c0"
PREFIX = "visual-subject-slot-1|"
ARMS = ("literal", "first", "pointer")


@contextmanager
def locked():
    WORK.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def publish(tmp, files, receipt, destination):
    for name in files:
        (tmp / name).replace(WORK / name)
    write_json(tmp / destination.name, receipt)
    (tmp / destination.name).replace(destination)


def prepare():
    check(PROTOCOL, PROTOCOL_SHA)
    check(prior.EVIDENCE / "sources.json", OLD_SHA)
    for path, h in INPUTS.items():
        check(path, h)
    dest = EVIDENCE / "sources.json"
    if dest.exists():
        receipt = load(dest)
        for name, h in receipt["files"].items():
            check(WORK / name, h)
        return receipt

    held = {r["normalized_sha256"] for r in load(prior.EVIDENCE / "sources.json")["locators"]}
    if len(held) != 256:
        raise ValueError("Previous frozen panel is incomplete")
    val = {normalized(s) for _, s in source_rows(VALID)}
    asset = {normalized(s) for s in ASSET.read_text().splitlines()}
    tune = list(source_rows(TUNE))
    counts, eligible, seen = Counter(), [], set()
    for index, text in tune:
        key = normalized(text)
        if digest(key.encode()) in held:
            counts["old_tune"] += 1
        elif key in val or key in asset:
            counts["older_validation"] += 1
        elif key in seen:
            counts["duplicate"] += 1
        elif not 8 <= len(text.split()) <= 100:
            counts["word_limit"] += 1
        else:
            eligible.append((digest((PREFIX + key).encode()), index, key, text))
            seen.add(key)
    rows, locators = [], []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(tmp / "inputs.zip", "w") as archive:
            images = Pictures(archive)
            for rank_hash, i, key, text in sorted(eligible):
                try:
                    runs = tokens(text)
                except ValueError:
                    counts["unrenderable_in_ranked_prefix"] += 1
                    continue
                blob = as_png(picture(runs))
                if groups_from_png(blob) != [runs]:
                    raise ValueError(f"Input PNG roundtrip failed at tune row {i}")
                case = f"tune/{len(rows):03d}"
                name = images.put(case + "/source.png", blob)
                loc = dict(
                    case=case,
                    row=i,
                    normalized_sha256=digest(key.encode()),
                    order_sha256=rank_hash,
                    words=len(runs),
                )
                locators.append(loc)
                rows.append(dict(**loc, text=text, member=name, png=images.hashes[name]))
                if len(rows) == 384:
                    break
        if len(rows) != 384:
            raise ValueError("Too few eligible new tune sources")
        counts["selected"] = len(rows)
        counts["unselected_after_cutoff"] = len(tune) - sum(counts.values())
        write_json(tmp / "inputs.json", rows)
        files = {n: file_hash(tmp / n) for n in ("inputs.json", "inputs.zip")}
        rec = dict(
            schema=1,
            protocol=PROTOCOL_SHA,
            prior_sources=OLD_SHA,
            inputs={p.name: h for p, h in INPUTS.items()},
            upstream=load(prior.EVIDENCE / "sources.json")["upstream"],
            row_index_base=0,
            order_prefix=PREFIX,
            normalization="casefold and whitespace split/join",
            tune_rows=len(tune),
            tune_distinct=len({normalized(s) for _, s in tune}),
            old_tune_families=len(held),
            validation_families=len(val),
            asset_families=len(asset),
            eligible_by_text_length=len(eligible),
            classification=counts,
            selected=len(rows),
            selected_old_tune_overlap=len({r["normalized_sha256"] for r in rows} & held),
            selected_validation_overlap=sum(normalized(r["text"]) in val for r in rows),
            selected_asset_overlap=sum(normalized(r["text"]) in asset for r in rows),
            locators=locators,
            files=files,
        )
        publish(tmp, files, rec, dest)
    return rec


SOURCE_SHA = "b5d9648755aded9a49d3b191fd423a9e6a538e54758a6a39f2d22beaa3261d54"
PARENT_FIT = "01786c99b4b76b4547aacf9e19335470fedf26b23687f55a4aba4a64f0321ed2"
PRONOUNS = ("He", "She", "It", "They")


def addresses(splice):
    """Zero-based, half-open source slices, irrespective of spelling or punctuation."""
    return [
        (start, start + width)
        for start in range(max(0, splice - 32), splice)
        for width in range(1, min(4, splice - start) + 1)
    ]


def panels_for(ledger):
    unselected = [r["case"] for r in ledger[:32]]
    active = [r["case"] for r in ledger if r["arms"]["pointer"]["metadata"]["triggered"]]
    triggered = active[:32]
    return dict(
        unselected=unselected,
        triggered=triggered,
        overlap=[c for c in unselected if c in triggered],
        triggered_population=len(active),
    )


def literal_site(src, groups, decision):
    """Recover the inserted part from the parent's actual retained prefix/suffix."""
    if not decision["split"]:
        if groups != [src]:
            raise ValueError("Abstention changed source pixels")
        return False
    i, n = decision["splice"], decision["consumed"]
    if not (0 <= i <= i + n <= len(src)) or len(groups) != 2:
        raise ValueError("Invalid parent splice")
    suffix = src[i + n :]
    if groups[0][:i] != src[:i] or not suffix or groups[1][-len(suffix) :] != suffix:
        raise ValueError("Parent did not preserve the declared prefix and suffix")
    return len(groups[1]) > len(suffix) and groups[1][0] in {word(t) for t in PRONOUNS}


def check_action(arm, src, parent, decision, trigger, result, meta):
    if not isinstance(meta["triggered"], bool) or meta["triggered"] != trigger:
        raise ValueError(f"{arm} disagrees with the independently computed trigger")
    splice = decision.get("splice")
    if decision["split"] and meta["splice"] != splice:
        raise ValueError(f"{arm} changed the parent splice")
    if meta["literal_decision"] != decision:
        raise ValueError("Stored literal operation differs from the independent parent replay")
    selected = meta["selected_span"]
    if arm == "literal" or not trigger:
        if selected is not None or result != parent:
            raise ValueError(f"{arm} changed literal output outside a replacement")
        return
    if not isinstance(selected, (tuple, list)) or tuple(selected) not in addresses(splice):
        raise ValueError(f"{arm} selected an address outside the registered pool")
    a, b = selected
    if arm == "first" and (a, b) != (max(0, splice - 32), min(max(0, splice - 32) + 2, splice)):
        raise ValueError("First control used the wrong address")
    if result != [parent[0], src[a:b] + parent[1][1:]]:
        raise ValueError(f"{arm} changed ink outside the initial pronoun")


def freeze_predictions(cohort, bindings):
    from ilm.visual_lm.clause_split import ClauseSplitter
    from ilm.visual_lm.subject_pointer import PicturedSubjectWriter

    original_model = ClauseSplitter(prior.MODEL, "literal")
    models = {a: PicturedSubjectWriter(MODEL, a) for a in ARMS}
    rows = load(WORK / "inputs.json")
    reader, ledger, masked = Readback(rows), [], []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(WORK / "inputs.zip") as zin, ZipFile(tmp / "emissions.zip", "w") as zout:
            outputs = Pictures(zout)
            if zin.namelist() != [r["member"] for r in rows]:
                raise ValueError("Input PNG inventory changed")
            for row in rows:
                case = row["case"]
                raw = zin.read(row["member"])
                if digest(raw) != row["png"]:
                    raise ValueError(f"Input PNG changed at {case}")
                (src,) = groups_from_png(raw)
                if src != tokens(row["text"]) or as_png(picture(src)) != raw:
                    raise ValueError("Source run or raster roundtrip failed")
                (source_label,) = reader.decode([src], row["text"])
                parent, decision = original_model.answer(raster(raw))
                trigger = literal_site(src, parent, decision)
                arms, choices = {}, {}
                for arm in ARMS:
                    pred, meta = models[arm].answer(raster(raw))
                    check_action(arm, src, parent, decision, trigger, pred, meta)
                    emitted = as_png(grouped_picture(pred))
                    actual = groups_from_png(emitted)
                    if actual != pred or as_png(grouped_picture(actual)) != emitted:
                        raise ValueError(f"Native PNG failed roundtrip: {case}/{arm}")
                    labels = reader.decode(actual, row["text"])
                    if [tokens(t) for t in labels] != actual:
                        raise ValueError("Sentence labels failed optical readback")
                    name = outputs.put(f"{case}/{arm}.png", emitted)
                    png = outputs.hashes[name]
                    rid = digest((NAME + "|" + case + "|" + png).encode())[:24]
                    if choices.setdefault(rid, labels) != labels:
                        raise ValueError("Choice ID collision")
                    arms[arm] = dict(
                        member=name,
                        png=png,
                        id=rid,
                        sentences=len(actual),
                        words=sum(map(len, actual)),
                        metadata=meta,
                    )
                ledger.append(dict(case=case, row=row["row"], source_png=row["png"], arms=arms))
                masked.append(dict(case=case, source=source_label, choices=dict(sorted(choices.items()))))
        panels = panels_for(ledger)
        wanted = set(panels["unselected"] + panels["triggered"])
        blind = [q for q in masked if q["case"] in wanted]
        if len({k for q in blind for k in q["choices"]}) != sum(len(q["choices"]) for q in blind):
            raise ValueError("Choice IDs reused across cases")
        for name, data in [("ledger.json", ledger), ("panels.json", panels), ("blind.json", blind)]:
            write_json(tmp / name, data)
        files = {
            name: file_hash(tmp / name)
            for name in ("emissions.zip", "ledger.json", "panels.json", "blind.json")
        }
        freeze = dict(
            bindings=bindings,
            inputs=cohort["files"],
            files=files,
            outputs=len(rows) * len(ARMS),
            review_cases=len(blind),
            review_choices=sum(len(q["choices"]) for q in blind),
        )
        publish(tmp, files, freeze, WORK / "prediction_freeze.json")
    return freeze


def selected_targets(rows, freeze):
    """Decode the held target column only after authenticating the complete on-disk prediction freeze."""
    if freeze != load(WORK / "prediction_freeze.json") or freeze["outputs"] != 384 * len(ARMS):
        raise ValueError("Incomplete prediction freeze")
    for name, h in freeze["files"].items():
        check(WORK / name, h)
    check(TUNE, INPUTS[TUNE])
    wanted = {r["row"]: r["text"] for r in rows}
    found = {}
    with TUNE.open("rb") as stream:
        for i, raw in enumerate(stream):
            if i in wanted:
                src, target = raw.rstrip(b"\r\n").split(b"\t", 1)
                if src.decode() != wanted[i] or b"\t" in target:
                    raise ValueError("Frozen locator differs from tune source")
                found[i] = target.decode()
    if found.keys() != wanted.keys():
        raise ValueError("Missing references")
    return found


def opening_matches(src, pool, opening, punctuation):
    """All addresses of the longest matching eligible prefix of sentence two."""
    matches = []
    for start, end in pool:
        width = end - start
        if width == 1 and punctuation:
            continue
        if width <= len(opening) and src[start:end] == opening[:width]:
            matches.append((start, end))
    longest = max((end - start for start, end in matches), default=0)
    return [s for s in matches if s[1] - s[0] == longest]


def capture_summary(records):
    """Every row in this denominator has at least one equivalent source address."""
    summary = Counter(denominator=0, unique=0, ambiguous=0, equivalent_addresses=0, first=0, pointer=0)
    for choices, arms in records:
        if not choices:
            raise ValueError("Unidentifiable reference in conditional denominator")
        summary["denominator"] += 1
        summary["unique" if len(choices) == 1 else "ambiguous"] += 1
        summary["equivalent_addresses"] += len(choices)
        for arm in ("first", "pointer"):
            summary[arm] += tuple(arms[arm]["metadata"]["selected_span"]) in choices
    return summary


def score(freeze):
    import unicodedata

    rows = load(WORK / "inputs.json")
    targets = selected_targets(rows, freeze)
    ledger = load(WORK / "ledger.json")
    panels = panels_for(ledger)
    if panels != load(WORK / "panels.json"):
        raise ValueError("Masked panels disagree with the frozen trigger records")
    metrics = {
        a: Counter(
            total=0,
            one_sentence=0,
            two_sentences=0,
            changed_from_literal=0,
            exact_first_group_of_two=0,
            exact_second_group_of_two=0,
            exact_two_sentence_match=0,
        )
        for a in ARMS
    }
    cohorts = {
        k: []
        for k in (
            "observed_opening_at_model_splice",
            "eligible_reference_address",
            "equal_splice_and_known_address",
            "equal_consumed_interval_and_known_address",
        )
    }
    counts = Counter(
        total=len(rows),
        triggered=0,
        triggered_valid_reference=0,
        eligible_alignment=0,
        eligible_inserted_opening=0,
        reference_bank_capture=0,
        reference_bank_ambiguous=0,
        triggered_eligible_alignment=0,
        triggered_eligible_inserted_opening=0,
        triggered_equal_splice=0,
        triggered_equal_interval=0,
        model_candidate_addresses=0,
        model_bank_capture=0,
        model_bank_ambiguous=0,
    )
    reasons, scores = Counter(), []
    with ZipFile(WORK / "inputs.zip") as zin, ZipFile(WORK / "emissions.zip") as zout:
        members = [r["arms"][a]["member"] for r in ledger for a in ARMS]
        if zout.namelist() != members or len(set(members)) != freeze["outputs"]:
            raise ValueError("Wrong archive inventory")
        for row, record in zip(rows, ledger, strict=True):
            if (row["row"], row["case"]) != (record["row"], record["case"]):
                raise ValueError("Source/ledger mismatch")
            blob = zin.read(row["member"])
            if digest(blob) != record["source_png"]:
                raise ValueError("Archived source changed")
            (src,) = groups_from_png(blob)
            arms = record["arms"]
            meta = arms["literal"]["metadata"]
            trigger, splice = meta["triggered"], meta["splice"]
            pool = addresses(splice) if trigger else []
            counts["triggered"] += trigger
            counts["model_candidate_addresses"] += len(pool)
            target = targets[row["row"]]
            ref, error = reference_groups(target)
            detail = dict(
                case=row["case"],
                target_sha256=digest(target.encode()),
                triggered=trigger,
                model_pool_count=len(pool),
                model_splice=splice,
                arms={},
            )
            emitted = {}
            for arm in ARMS:
                info = arms[arm]
                raw = zout.read(info["member"])
                if digest(raw) != info["png"]:
                    raise ValueError(f"Archived output changed at {row['case']}/{arm}")
                group = groups_from_png(raw)
                emitted[arm] = group
                if len(group) != info["sentences"] or sum(map(len, group)) != info["words"]:
                    raise ValueError("Native output dimensions differ from ledger")
                two = len(group) == 2
                hits = [bool(two and ref and group[i] == ref[i]) for i in range(2)]
                if all(hits) != (group == ref):
                    raise ValueError("Whole-reference and both-group comparisons disagree")
                m = metrics[arm]
                m["total"] += 1
                m["two_sentences" if two else "one_sentence"] += 1
                m["changed_from_literal"] += info["png"] != arms["literal"]["png"]
                m["exact_first_group_of_two"] += hits[0]
                m["exact_second_group_of_two"] += hits[1]
                m["exact_two_sentence_match"] += all(hits)
                detail["arms"][arm] = dict(
                    group_matches=hits, exact=all(hits), selected_span=info["metadata"]["selected_span"]
                )
            if error:
                reasons[error] += 1
                detail["reason"] = error
                scores.append(detail)
                continue

            first_text = target.split("<::::>")[1].split()[0]
            punct = (
                len(ref[1][0]) == CELL**2
                and len(first_text) == 1
                and (unicodedata.category(first_text).startswith("P") or first_text in string.punctuation)
            )
            counts["triggered_valid_reference"] += trigger
            observed = opening_matches(src, pool, ref[1][:4], punct)
            detail["model_splice_longest_opening_addresses"] = observed
            if observed:
                counts["model_bank_capture"] += 1
                counts["model_bank_ambiguous"] += len(observed) > 1
                cohorts["observed_opening_at_model_splice"].append((observed, arms))

            alignment = reference_support(src, ref)
            detail["alignment"] = alignment
            if alignment["registered"] != "supported":
                reason = alignment["registered"]
            else:
                counts["eligible_alignment"] += 1
                counts["triggered_eligible_alignment"] += trigger
                gold_splice = alignment["prefix"]
                same = trigger and splice == gold_splice
                equal_interval = same and meta["literal_decision"]["consumed"] == alignment["source_middle"]
                counts["triggered_equal_splice"] += same
                counts["triggered_equal_interval"] += equal_interval
                inserted = len(ref[1]) - alignment["suffix"]
                gold = opening_matches(src, addresses(gold_splice), ref[1][: min(4, inserted)], punct)
                detail.update(
                    inserted_second_words=inserted,
                    reference_pool_count=len(addresses(gold_splice)),
                    gold_addresses=gold,
                    equal_splice=same,
                    equal_interval=equal_interval,
                )
                counts["eligible_inserted_opening"] += inserted > 0
                counts["triggered_eligible_inserted_opening"] += trigger and inserted > 0
                if gold:
                    reason = "identifiable"
                    counts["reference_bank_capture"] += 1
                    counts["reference_bank_ambiguous"] += len(gold) > 1
                    if trigger:
                        cohorts["eligible_reference_address"].append((gold, arms))
                        if same:
                            cohorts["equal_splice_and_known_address"].append((gold, arms))
                        if equal_interval:
                            cohorts["equal_consumed_interval_and_known_address"].append((gold, arms))
                        width = gold[0][1] - gold[0][0]
                        for arm in ARMS:
                            detail["arms"][arm]["emitted_opening_prefix_match"] = (
                                emitted[arm][1][:width] == ref[1][:width]
                            )
                            span = arms[arm]["metadata"]["selected_span"]
                            detail["arms"][arm]["slot_ink_match"] = (
                                (width == 1 and emitted[arm][1][0] == ref[1][0])
                                if span is None
                                else src[span[0] : span[1]] == ref[1][:width]
                            )
                else:
                    reason = (
                        "opening_outside_inserted_middle"
                        if inserted == 0
                        else "no_eligible_repeated_opening"
                    )
            reasons[reason] += 1
            detail["reason"] = reason
            scores.append(detail)
    summaries = {k: capture_summary(v) for k, v in cohorts.items()}
    for key, flag in (
        ("eligible_reference_address", None),
        ("equal_splice_and_known_address", "equal_splice"),
        ("equal_consumed_interval_and_known_address", "equal_interval"),
    ):
        eligible = [
            s
            for s in scores
            if s["triggered"] and s["reason"] == "identifiable" and (flag is None or s[flag])
        ]
        if len(eligible) != summaries[key]["denominator"]:
            raise ValueError("Conditional cohort recount mismatch")
        for metric in ("emitted_opening_prefix_match", "slot_ink_match"):
            summaries[key][metric] = {arm: sum(s["arms"][arm][metric] for s in eligible) for arm in ARMS}
    if (
        len(scores) != 384
        or sum(reasons.values()) != len(scores)
        or counts["triggered"] != panels["triggered_population"]
    ):
        raise ValueError("Reference accounting failed")
    return scores, dict(
        arms=metrics, reference_cases=counts, reference_reasons=reasons, conditional=summaries
    )


def fit_bindings():
    path = EVIDENCE / "fit.json"
    fit = load(path)
    private = WORK.parent / "training"
    check(path, "50fbb3cd47480cd4dad3fcdadf597087c177485e730aac21fbc29e1734afe076")
    check(private / "registration.json", fit["registration"])
    if load(private / "registration.json")["bindings"] != fit["bindings"]:
        raise ValueError("Training code and input registration differs from fit")
    for name, h in fit["bindings"].items():
        check(ROOT / name, h)
    for name, h in fit["private"].items():
        check(private / name, h)
    check(MODEL / "pointer.npz", fit["weights"])
    check(prior.EVIDENCE / "fit.json", PARENT_FIT)
    parent = prior.training_bindings()
    if (
        fit["cohort_rows"] != parent["training_rows"]
        or parent["training_tune_overlap"] != 0
        or fit["address_space_limit"] > 6 << 30
        or fit["cpu_count"] > 2
        or fit["training_restore_decisions"] != fit["counts"]["supervised"]
    ):
        raise ValueError("Wrong cohort, training restore, or resource limits")
    return dict(
        sources=SOURCE_SHA,
        protocol=PROTOCOL_SHA,
        fit=file_hash(path),
        weights=fit["weights"],
        registration=fit["registration"],
        parent_fit=PARENT_FIT,
        parent_weights=parent["weights"],
        training_rows=parent["training_rows"],
        training_families=parent["training_families"],
        training_tune_overlap=0,
        parent_ordered_rows=parent["ordered_row_digest"],
        evaluator=file_hash(Path(__file__)),
        shared_evaluation_code=file_hash(Path(prior.__file__)),
    )


def evaluate():
    cohort = prepare()
    check(EVIDENCE / "sources.json", SOURCE_SHA)
    bindings = fit_bindings()
    result_path = EVIDENCE / "emissions.json"
    if result_path.exists():
        r = load(result_path)
        if r["bindings"] != bindings:
            raise ValueError("Completed evaluation belongs to other bindings")
        for path, h in r["files"].items():
            check(WORK / path, h)
        return r
    frozen_path = WORK / "prediction_freeze.json"
    freeze = load(frozen_path) if frozen_path.exists() else freeze_predictions(cohort, bindings)
    if freeze["bindings"] != bindings or freeze["inputs"] != cohort["files"]:
        raise ValueError("Predictions do not match frozen sources and model")
    check(MODEL / "pointer.npz", bindings["weights"])
    check(EVIDENCE / "fit.json", bindings["fit"])
    scores, stats = score(freeze)
    panels = load(WORK / "panels.json")
    by_case = {r["case"]: r for r in scores}
    panel_exact = {
        kind: {arm: sum(by_case[c]["arms"][arm]["exact"] for c in panels[kind]) for arm in ARMS}
        for kind in ("unselected", "triggered")
    }
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        write_json(tmp / "exact.json", scores)
        files = {
            **cohort["files"],
            **freeze["files"],
            "prediction_freeze.json": file_hash(frozen_path),
            "exact.json": file_hash(tmp / "exact.json"),
        }
        result = dict(
            schema=1,
            bindings=bindings,
            files=files,
            outputs=freeze["outputs"],
            native_pngs=cohort["selected"] + freeze["outputs"],
            **stats,
            panels=panels,
            panel_exact=panel_exact,
            review_cases=freeze["review_cases"],
            review_choices=freeze["review_choices"],
            reference_method={
                "full": "Equality of both complete ordered groups of word-image bytes.",
                "addresses": "Zero-based half-open intervals of width 1–4 in the 32 words before each splice.",
                "observed": "Longest matching prefix (up to 4 words) of actual second-sentence opening in the predicted bank, regardless of human alignment.",
                "registered": "Longest opening inside the inserted part of the human second sentence at the registered one-splice alignment. Every optical occurrence of equal maximal width is correct.",
                "conditional": "Each identifiable triggered case counts once. Equal splice matches the human splice start; equal interval also matches the consumed source width.",
                "address_vs_ink": "Address match accepts every equivalent gold location. Slot ink compares only the replacement word or phrase; emitted opening prefix also permits words following the slot.",
                "interpretation": "A repeated reference opening is an optical proxy for a subject. These counts measure reference agreement, not grammatical roles.",
            },
        )
        publish(tmp, ["exact.json"], result, result_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    with locked():
        if args.command == "prepare":
            print(json.dumps(prepare()["classification"]))
        else:
            result = evaluate()
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in (
                            "outputs",
                            "arms",
                            "reference_cases",
                            "conditional",
                            "review_cases",
                            "review_choices",
                        )
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
