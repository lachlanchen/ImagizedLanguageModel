"""Freeze source-only selection, seal raster predictions, then score optical references."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import resource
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
    write_json,
)

NAME = "visual_clause_boundary"
WORK = ROOT / "artifacts" / NAME / "eval"
EVIDENCE = ROOT / "references/evidence" / NAME
MODEL = ROOT / "models" / NAME
PROTOCOL = ROOT / "references/visual_clause_boundary_protocol.md"
PROTOCOL_SHA = "3e1af34eadc3d78e5efe635cc081cc3b2e9461815049765d2fda73459bfa631a"
OLD_SHA = "16d5c258e748549804ced5c2552332968f8508919a8ba73afd6aa9403a4fb6c0"
POINTER_SOURCES = ROOT / "references/evidence/pictured_subject_pointer/sources.json"
POINTER_SHA = "b5d9648755aded9a49d3b191fd423a9e6a538e54758a6a39f2d22beaa3261d54"
PREFIX = "contextual-visual-boundary-1|"
ARMS = ("literal", "position", "learned")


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
    check(POINTER_SOURCES, POINTER_SHA)
    for path, h in INPUTS.items():
        check(path, h)
    dest = EVIDENCE / "sources.json"
    if dest.exists():
        receipt = load(dest)
        for name, h in receipt["files"].items():
            check(WORK / name, h)
        return receipt

    held = {r["normalized_sha256"] for r in load(prior.EVIDENCE / "sources.json")["locators"]}
    pointer_held = {r["normalized_sha256"] for r in load(POINTER_SOURCES)["locators"]}
    if len(held) != 256 or len(pointer_held) != 384 or held & pointer_held:
        raise ValueError("Previous frozen panel is incomplete")
    val = {normalized(s) for _, s in source_rows(VALID)}
    asset = {normalized(s) for s in ASSET.read_text().splitlines()}
    tune = list(source_rows(TUNE))
    counts, eligible, seen = Counter(), [], set()
    for index, text in tune:
        key = normalized(text)
        if digest(key.encode()) in pointer_held:
            counts["prior_pointer_tune"] += 1
        elif digest(key.encode()) in held:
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
            prior_sources={"clause_split": OLD_SHA, "subject_pointer": POINTER_SHA},
            inputs={p.name: h for p, h in INPUTS.items()},
            upstream=load(prior.EVIDENCE / "sources.json")["upstream"],
            row_index_base=0,
            order_prefix=PREFIX,
            normalization="casefold and whitespace split/join",
            tune_rows=len(tune),
            tune_distinct=len({normalized(s) for _, s in tune}),
            old_tune_families=len(held),
            prior_pointer_families=len(pointer_held),
            validation_families=len(val),
            asset_families=len(asset),
            eligible_by_text_length=len(eligible),
            classification=counts,
            selected=len(rows),
            selected_old_tune_overlap=len({r["normalized_sha256"] for r in rows} & held),
            selected_pointer_overlap=len({r["normalized_sha256"] for r in rows} & pointer_held),
            selected_validation_overlap=sum(normalized(r["text"]) in val for r in rows),
            selected_asset_overlap=sum(normalized(r["text"]) in asset for r in rows),
            locators=locators,
            files=files,
        )
        publish(tmp, files, rec, dest)
    return rec


SOURCE_SHA = "27e57fdbb162282cf4a12fe520005f4dc3e17299415d8cf9c871f6aca4956f63"
PARENT_FIT = "01786c99b4b76b4547aacf9e19335470fedf26b23687f55a4aba4a64f0321ed2"


def ranked_sites(bank, words):
    """Independently enumerate the frozen literal bank, retaining its best legal edit per splice."""
    ids = [bytes.fromhex(digest(w)) for w in words]
    found = {}
    for (left, width, right), table in bank.tables.items():
        for i in range(3, len(words) - width - 2):
            key = (
                tuple(ids[i - left : i]),
                tuple(ids[i : i + width]),
                tuple(ids[i + width : i + width + right]),
            )
            for order, stable, action, _, _ in table.get(key, ()):
                if len(words) - width + len(action) - 1 > 100:
                    continue
                rank = (*order, i, stable)
                if i in found and rank >= found[i][0]:
                    continue
                brk = action.index(None)
                output = [
                    words[:i] + [bank.ink[k] for k in action[:brk]],
                    [bank.ink[k] for k in action[brk + 1 :]] + words[i + width :],
                ]
                found[i] = rank, output, digest(stable.encode())
    return found


def native(groups):
    raw = as_png(grouped_picture(groups))
    decoded = groups_from_png(raw)
    if decoded != groups or as_png(grouped_picture(decoded)) != raw:
        raise ValueError("Native sentence groups failed reversible PNG readback")
    return raw, decoded


def panels_for(ledger):
    unselected = [r["case"] for r in ledger[:32]]
    differing = [r["case"] for r in ledger if r["arms"]["literal"]["png"] != r["arms"]["learned"]["png"]]
    disagreement = differing[:32]
    return dict(
        unselected=unselected,
        disagreement=disagreement,
        overlap=[c for c in unselected if c in disagreement],
        disagreement_population=len(differing),
    )


def compare_public_sites(writer, image, pool):
    proposals = writer.proposals(image)
    ordered = sorted(pool, key=lambda i: pool[i][0])
    if [p["splice"] for p in proposals] != ordered:
        raise ValueError("Public candidate sites or their original ranking changed")
    for rank, p in enumerate(proposals):
        _, groups, operation = pool[p["splice"]]
        if (
            p["groups"] != groups
            or p["literal_decision"]["operation"] != operation
            or p["literal_rank"] != rank
            or p["literal_best"] != (rank == 0)
        ):
            raise ValueError("Public candidate groups differ from independent literal realization")
    if not proposals:
        return dict.fromkeys(ARMS)
    return dict(
        literal=ordered[0],
        position=max(proposals, key=lambda p: p["position_score"])["splice"],
        learned=max(proposals, key=lambda p: p["learned_score"])["splice"],
    )


def chosen_site(metadata):
    return metadata["splice"]


def freeze(cohort, bindings):
    from ilm.visual_lm.clause_split import ClauseSplitter
    from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter

    bank = ClauseSplitter(prior.MODEL, "literal")
    writers = {a: ClauseBoundaryWriter(MODEL, a) for a in ARMS}
    rows = load(WORK / "inputs.json")
    reader = Readback(rows)
    ledger, masked, candidates = [], [], []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(WORK / "inputs.zip") as zin, ZipFile(tmp / "emissions.zip", "w") as zout, ZipFile(
            tmp / "candidates.zip", "w"
        ) as zbank:
            outs, site_pngs = Pictures(zout), Pictures(zbank)
            if zin.namelist() != [r["member"] for r in rows]:
                raise ValueError("Input archive inventory changed")
            for row in rows:
                case = row["case"]
                raw = zin.read(row["member"])
                if digest(raw) != row["png"]:
                    raise ValueError("Source PNG digest changed")
                image = raster(raw)
                (src,) = groups_from_png(raw)
                if src != tokens(row["text"]) or as_png(picture(src)) != raw:
                    raise ValueError("Source PNG readback changed")
                (source_label,) = reader.decode([src], row["text"])
                pool = ranked_sites(bank, src)
                expected_sites = compare_public_sites(writers["learned"], image, pool)
                parent, pm = bank.answer(image)
                top = min(pool, key=lambda i: pool[i][0]) if pool else None
                if top != pm.get("splice") or parent != (pool[top][1] if pool else [src]):
                    raise ValueError("Ranking available winners did not reproduce original literal output")
                sites = []
                for i in sorted(pool):
                    _, g, op = pool[i]
                    pixels, _ = native(g)
                    member = site_pngs.put(f"{case}/site-{i:03d}.png", pixels)
                    sites.append(dict(splice=i, operation=op, member=member, png=site_pngs.hashes[member]))
                candidates.append(dict(case=case, literal_splice=top, sites=sites))
                arms, choices = {}, {}
                for arm, writer in writers.items():
                    pred, meta = writer.answer(image.copy())
                    chosen = chosen_site(meta)
                    if chosen != expected_sites[arm]:
                        raise ValueError(f"{arm} selected a site inconsistent with its registered scores")
                    if chosen not in pool and (pool or chosen is not None):
                        raise ValueError(f"{arm} selected unavailable site")
                    if pred != (pool[chosen][1] if pool else [src]) or (arm == "literal" and chosen != top):
                        raise ValueError(f"{arm} changed the literal candidate ink")
                    pixels, g = native(pred)
                    sentences = reader.decode(g, row["text"])
                    if [tokens(s) for s in sentences] != g:
                        raise ValueError("Sentence labels fail to reproduce the emitted ink")
                    member = outs.put(f"{case}/{arm}.png", pixels)
                    png = outs.hashes[member]
                    rid = digest((NAME + "|" + case + "|" + png).encode())[:24]
                    if choices.setdefault(rid, sentences) != sentences:
                        raise ValueError("Opaque choice ID collision")
                    arms[arm] = dict(
                        member=member,
                        png=png,
                        id=rid,
                        sentences=len(g),
                        words=sum(map(len, g)),
                        metadata=meta,
                    )
                ledger.append(dict(case=case, row=row["row"], source_png=row["png"], arms=arms))
                masked.append(dict(case=case, source=source_label, choices=dict(sorted(choices.items()))))
        panels = panels_for(ledger)
        selected = set(panels["unselected"] + panels["disagreement"])
        blind = [q for q in masked if q["case"] in selected]
        if len({k for q in blind for k in q["choices"]}) != sum(len(q["choices"]) for q in blind):
            raise ValueError("Opaque IDs reused across cases")
        for name, data in (
            ("ledger.json", ledger),
            ("sites.json", candidates),
            ("panels.json", panels),
            ("blind.json", blind),
        ):
            write_json(tmp / name, data)
        files = {
            n: file_hash(tmp / n)
            for n in (
                "ledger.json",
                "sites.json",
                "panels.json",
                "blind.json",
                "emissions.zip",
                "candidates.zip",
            )
        }
        rec = dict(
            bindings=bindings,
            files=files,
            inputs=cohort["files"],
            outputs=len(rows) * len(ARMS),
            candidate_pngs=sum(len(c["sites"]) for c in candidates),
            review_cases=len(blind),
            review_choices=sum(len(q["choices"]) for q in blind),
        )
        publish(tmp, files, rec, WORK / "prediction_freeze.json")
    return rec


def selected_targets(rows, prediction):
    if prediction != load(WORK / "prediction_freeze.json") or prediction["outputs"] != 1152:
        raise ValueError("All three final predictions must be sealed before target access")
    for name, h in prediction["files"].items():
        check(WORK / name, h)
    check(TUNE, INPUTS[TUNE])
    wanted = {r["row"]: r["text"] for r in rows}
    targets = {}
    with TUNE.open("rb") as stream:
        for i, raw in enumerate(stream):
            if i in wanted:
                source, target = raw.rstrip(b"\r\n").split(b"\t", 1)
                if source.decode() != wanted[i] or b"\t" in target:
                    raise ValueError("Invalid frozen reference locator")
                targets[i] = target.decode()
    if targets.keys() != wanted.keys():
        raise ValueError("Missing tune references")
    return targets


def checked_groups(archive, rec):
    raw = archive.read(rec["member"])
    if digest(raw) != rec["png"]:
        raise ValueError("Archived PNG mismatch")
    return groups_from_png(raw)


def match(groups, ref):
    if ref is None:
        return dict(first=False, second=False, full=False)
    return dict(
        first=groups[0] == ref[0], second=len(groups) == 2 and groups[1] == ref[1], full=groups == ref
    )


def score(prediction, tmp):
    from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter

    supplied_writer = ClauseBoundaryWriter(MODEL, "literal")
    rows = load(WORK / "inputs.json")
    ledger = load(WORK / "ledger.json")
    sites = load(WORK / "sites.json")
    targets = selected_targets(rows, prediction)
    stats = {
        a: Counter(total=0, two_sentences=0, first=0, second=0, full=0, changed_from_literal=0)
        for a in ARMS
    }
    reach = Counter(total=0, any_site=0, candidates=0, first=0, second=0, full=0)
    supplied = {
        s: Counter(denominator=0, available=0, unavailable=0, first=0, second=0, full=0)
        for s in ("all_renderable", "registered_eligible")
    }
    alignment_counts = Counter()
    scored = []
    with ZipFile(WORK / "inputs.zip") as zin, ZipFile(WORK / "emissions.zip") as zout, ZipFile(
        WORK / "candidates.zip"
    ) as zbank, ZipFile(tmp / "supplied.zip", "w") as zforced:
        forced_images = Pictures(zforced)
        expected = [info["member"] for r in sites for info in r["sites"]]
        if zbank.namelist() != expected or len(set(expected)) != prediction["candidate_pngs"]:
            raise ValueError("Candidate archive inventory differs from the freeze")
        if zout.namelist() != [r["arms"][a]["member"] for r in ledger for a in ARMS]:
            raise ValueError("Emission archive inventory differs from the freeze")
        for row, r, bank in zip(rows, ledger, sites, strict=True):
            if (r["case"], r["row"]) != (row["case"], row["row"]) or bank["case"] != r["case"]:
                raise ValueError("Case alignment failed")
            (src,) = checked_groups(zin, row)
            target = targets[row["row"]]
            ref, error = reference_groups(target)
            alignment = reference_support(src, ref) if ref else {"registered": error}
            reason = alignment["registered"]
            alignment_counts[reason] += 1
            gold = alignment.get("prefix")
            hits = {field: [] for field in ("first", "second", "full")}
            forced = None
            for candidate in bank["sites"]:
                i = candidate["splice"]
                m = match(checked_groups(zbank, candidate), ref)
                for k, v in m.items():
                    if v:
                        hits[k].append(i)
                if i == gold:
                    forced = dict(**candidate, **m)
            reach.update(total=1, any_site=bool(bank["sites"]), candidates=len(bank["sites"]))
            for k, v in hits.items():
                reach[k] += bool(v)
            diagnostic = None
            if gold is not None:
                forced_groups, meta = supplied_writer.answer_at(raster(zin.read(row["member"])), gold)
                diagnostic_png, decoded = native(forced_groups)
                if (forced is None and (meta["split"] or decoded != [src])) or (
                    forced is not None
                    and (meta["splice"] != gold or digest(diagnostic_png) != forced["png"])
                ):
                    raise ValueError("Supplied-boundary call disagrees with sealed candidate or abstention")
                path = forced_images.put(r["case"] + "/supplied.png", diagnostic_png)
                diagnostic = dict(
                    member=path,
                    png=forced_images.hashes[path],
                    available=bool(forced),
                    metadata=meta,
                    **match(decoded, ref),
                )
            for key, totals in supplied.items():
                if ref is None or (key == "registered_eligible" and reason != "supported"):
                    continue
                totals["denominator"] += 1
                totals["available" if forced else "unavailable"] += 1
                if forced:
                    totals.update({k: int(forced[k]) for k in hits})
            case_scores = {}
            for a, rec in r["arms"].items():
                actual = checked_groups(zout, rec)
                ms = match(actual, ref)
                if bank["sites"] and any(
                    ms[k] and chosen_site(rec["metadata"]) not in hits[k] for k in hits
                ):
                    raise ValueError("Actual exact score exceeds candidate reachability")
                stats[a].update(
                    total=1,
                    two_sentences=len(actual) == 2,
                    changed_from_literal=rec["png"] != r["arms"]["literal"]["png"],
                    **ms,
                )
                case_scores[a] = ms
            scored.append(
                dict(
                    case=r["case"],
                    row=row["row"],
                    target_sha256=digest(target.encode()),
                    alignment=alignment,
                    supplied_boundary=gold,
                    supplied_candidate=forced,
                    supplied_output=diagnostic,
                    reachable_sites=hits,
                    arms=case_scores,
                )
            )
    if len(scored) != 384 or reach["candidates"] != prediction["candidate_pngs"]:
        raise ValueError("Evaluation denominators do not reconcile")
    return scored, dict(
        arms=stats, reachability=reach, supplied_boundary=supplied, reference_alignments=alignment_counts
    )


def fit_bindings():
    from ilm.visual_lm.clause_boundary import CONFIG, PARENT_SHA

    fit_path = EVIDENCE / "fit.json"
    fit = load(fit_path)
    training = WORK.parent / "training"
    check(training / "prepare.json", fit["preparation"])
    prep = load(training / "prepare.json")
    check(prior.EVIDENCE / "fit.json", PARENT_FIT)
    parent = load(prior.EVIDENCE / "fit.json")
    check(ROOT / "references/evidence/e66_frozen_join.json", fit["replay"])
    if (
        fit["status"] != "complete"
        or fit["config"] != CONFIG
        or CONFIG["epochs"] != 8
        or prep["config"] != CONFIG
        or prep["bindings"] != fit["bindings"]
        or prep["ordered_training_rows"] != parent["training"]["ordered_row_digest"]
        or fit["selected_rows"] != 100000
        or fit["supervised"] != prep["supervised"]
        or fit["total_examples"] != 8 * fit["supervised"]
        or fit["literal_bank"] != PARENT_SHA
    ):
        raise ValueError("Endpoint differs from the registered eight-epoch fit")
    if [r["epoch"] for r in fit["epochs"]] != list(range(1, 9)) or any(
        r["order"] != prep["epoch_orders"][str(r["epoch"])] or r["rows"] != fit["supervised"]
        for r in fit["epochs"]
    ):
        raise ValueError("Incomplete or inconsistent training history")
    for name, h in fit["bindings"].items():
        check(ROOT / name, h)
    model_files = {
        "boundary.safetensors": fit["weights"],
        "config.json": fit["model_config"],
        "operations.zip": PARENT_SHA,
    }
    for name, h in model_files.items():
        check(MODEL / name, h)
    return dict(
        fit=file_hash(fit_path),
        model_files=model_files,
        sources=SOURCE_SHA,
        protocol=PROTOCOL_SHA,
        preparation=fit["preparation"],
        e66_replay=fit["replay"],
        parent_fit=PARENT_FIT,
        training_rows=fit["selected_rows"],
        supervised=fit["supervised"],
        endpoint_epoch=8,
        evaluator=file_hash(Path(__file__)),
        shared_evaluation_code=file_hash(Path(prior.__file__)),
    )


def evaluate():
    cohort = prepare()
    check(EVIDENCE / "sources.json", SOURCE_SHA)
    bindings = fit_bindings()
    out = EVIDENCE / "emissions.json"
    if out.exists():
        receipt = load(out)
        if receipt["bindings"] != bindings:
            raise ValueError("Existing evaluation has different endpoint bindings")
        for name, h in receipt["files"].items():
            check(WORK / name, h)
        return receipt
    marker = WORK / "prediction_freeze.json"
    prediction = load(marker) if marker.exists() else freeze(cohort, bindings)
    if prediction["bindings"] != bindings or prediction["inputs"] != cohort["files"]:
        raise ValueError("Sealed predictions have different bindings")
    for name, h in bindings["model_files"].items():
        check(MODEL / name, h)
    panels = load(WORK / "panels.json")
    if panels != panels_for(load(WORK / "ledger.json")):
        raise ValueError("Panel selection changed after freeze")
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        scores, counts = score(prediction, tmp)
        by_case = {r["case"]: r for r in scores}
        panel_exact = {
            k: {a: sum(by_case[c]["arms"][a]["full"] for c in panels[k]) for a in ARMS}
            for k in ("unselected", "disagreement")
        }
        write_json(tmp / "exact.json", scores)
        new_files = ["exact.json", "supplied.zip"]
        files = {
            **cohort["files"],
            **prediction["files"],
            "prediction_freeze.json": file_hash(marker),
            **{name: file_hash(tmp / name) for name in new_files},
        }
        result = dict(
            schema=1,
            bindings=bindings,
            files=files,
            sources=384,
            outputs=prediction["outputs"],
            free_source_and_output_pngs=384 + prediction["outputs"],
            candidate_pngs=prediction["candidate_pngs"],
            supplied_pngs=counts["supplied_boundary"]["all_renderable"]["denominator"],
            **counts,
            panels=panels,
            panel_exact=panel_exact,
            review_cases=prediction["review_cases"],
            review_choices=prediction["review_choices"],
            reachability_definition="All available splices, one highest-ranked eligible literal action per splice. First and full scores use exact complete word-image groups.",
            diagnostic="Supply the optically shared prefix length to answer_at, using the frozen literal action at that site. Count unavailable sites separately and retain their actual abstention PNGs. The all-renderable and registered-eligible denominators are both reported.",
        )
        publish(tmp, new_files, result, out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    with locked():
        if args.command == "prepare":
            print(json.dumps(prepare()["classification"]))
        else:
            r = evaluate()
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "outputs",
                            "arms",
                            "reachability",
                            "supplied_boundary",
                            "review_cases",
                            "review_choices",
                        )
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
