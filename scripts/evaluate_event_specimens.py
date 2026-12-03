"""Evaluate the first 96 eligible PUD events with two registered EVOBC word images."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.span_image_writer import SpanImageWriter
from scripts import evaluate_span_specimens as published
from scripts.fit_visual_spans import Images
from scripts.read_event_arguments import ROLES, posterior, role_image
from scripts.train_discourse_twins import ROOT, digest

PROTOCOL = ROOT / "references/optical_event_specimens_protocol.md"
PROTOCOL_SHA = "0367e3c011f8fe9f6944cb9d9c70e0293b1eebac324260653dd52943445461c6"
SPECIMEN_RECORD = published.PUBLIC / "result.json"
SPECIMEN_SHA = "f66c041f654724591e5a63d38c08000d6e1ed60ed67d2d98cf3f65acbff34656"
WEIGHTS = ROOT / "models/optical_event_arguments"
OUTPUT = ROOT / "references/evidence/optical_event_arguments"
CAP = 96
ARMS = ("ink", "geometry")
VIEWS = ("english", "actor_yan", "actor_zhong")


def registered_tiles(images):
    if digest(SPECIMEN_RECORD) != SPECIMEN_SHA or digest(published.PARQUET) != published.PARQUET_SHA:
        raise ValueError("Changed EVOBC source or published specimen record")
    parent = json.loads(SPECIMEN_RECORD.read_bytes())
    treatments, provenance = published.tiles(SpanImageWriter(), images)
    if provenance != parent["specimens"]:
        raise ValueError("EVOBC identity or decoded pixels differ from the published tiles")
    return tuple(treatments["historical"]), provenance


def exclusion(words, predicate, actor, undergoer, tiles):
    n = len(words)
    if not (0 <= predicate < n and 0 <= actor <= n and 0 <= undergoer <= n):
        raise ValueError("Event index outside page and null support")
    if n in (actor, undergoer):
        return "absent_head"
    if len({predicate, actor, undergoer}) != 3:
        return "coincident_positions"
    if words.count(words[actor]) != 1 or words.count(words[undergoer]) != 1:
        return "repeated_head_ink"
    if any(tile in words for tile in tiles):
        return "specimen_already_on_page"
    return None


def read_view(words, predicate, gold, readers, images):
    page = picture(words)
    runs = tuple(word for line in read_runs(page) for word in line)
    if runs != words:
        raise ValueError("Native page did not preserve the input words")
    targets = {role: images.add(role_image(runs, gold[role])) for role in ROLES}
    arms = {}
    for arm, reader in readers.items():
        predictions = {}
        for role, p in zip(ROLES, posterior(reader, runs, predicate), strict=True):
            index = int(p.argmax())
            crop = images.add(role_image(runs, index))
            exact = crop == targets[role]
            if exact != (index == gold[role]):
                raise ValueError("Native crop and unique gold head position disagree")
            predictions[role] = dict(index=index, probabilities=p.tolist(), crop=crop, exact_crop=exact)
        arms[arm] = dict(roles=predictions, joint=all(v["exact_crop"] for v in predictions.values()))
    return dict(source=images.add(page), expected_crops=targets, arms=arms)


def evaluate(rows, tiles, readers, images):
    cases, skipped = [], Counter()
    for ordinal, (source_id, words, predicate, actor, undergoer, passive, inherited) in enumerate(rows):
        reason = exclusion(words, predicate, actor, undergoer, tiles)
        if reason:
            skipped[reason] += 1
            continue
        gold = dict(actor=int(actor), undergoer=int(undergoer))
        views = {"english": read_view(words, predicate, gold, readers, images)}
        for name, pair in zip(VIEWS[1:], (tiles, tiles[::-1]), strict=True):
            substituted = list(words)
            substituted[actor], substituted[undergoer] = pair
            views[name] = read_view(tuple(substituted), predicate, gold, readers, images)
        cases.append(dict(
            release_event_index=ordinal, source_id=source_id, predicate=int(predicate),
            gold=gold, null_index=len(words), passive=bool(passive), inherited=bool(inherited),
            views=views,
        ))
        if len(cases) == CAP:
            break
    return cases, dict(skipped)


def summarize(cases):
    summary = {}
    historical_by_arm = {}
    for arm in ARMS:
        counts = Counter(dict.fromkeys(VIEWS, 0))
        english_hits, historical_hits = [], []
        first = dict(success=None, failure=None)
        changes = []
        for case in cases:
            outcomes = {v: case["views"][v]["arms"][arm] for v in VIEWS}
            for v, outcome in outcomes.items():
                counts[v] += outcome["joint"]
            english = outcomes["english"]
            historical = all(outcomes[v]["joint"] for v in VIEWS[1:])
            english_hits.append(english["joint"])
            historical_hits.append(historical)
            address = {k: case[k] for k in ("release_event_index", "source_id", "predicate")}
            outcome_key = "success" if historical else "failure"
            if first[outcome_key] is None:
                first[outcome_key] = address
            for v in VIEWS[1:]:
                changed = {}
                for role in ROLES:
                    original = english["roles"][role]["index"]
                    replaced = outcomes[v]["roles"][role]["index"]
                    if original != replaced:
                        changed[role] = dict(english=original, substituted=replaced)
                if changed:
                    changes.append(dict(**address, view=v, changed_indices=changed))
        historical_by_arm[arm] = historical_hits
        summary[arm] = dict(
            families=len(cases), joint_by_view=dict(counts),
            both_substitutions=sum(historical_hits),
            english_vs_both_substitutions=paired_counts(english_hits, historical_hits, "english", "historical"),
            first_historical=first,
            index_changes_from_english=changes,
        )
    summary["paired_both_substitutions"] = paired_counts(
        historical_by_arm["ink"], historical_by_arm["geometry"], "ink", "geometry"
    )
    return summary


def paired_counts(left, right, left_name, right_name):
    counts = Counter(zip(left, right, strict=True))
    return {
        "both": counts[True, True], f"{left_name}_only": counts[True, False],
        f"{right_name}_only": counts[False, True], "neither": counts[False, False],
    }


def registered_readers():
    from ilm.visual_lm.event_arguments import ArgumentReader

    preparation = OUTPUT / "preparation.json"
    preparation_sha = digest(preparation)
    paths = {arm: WEIGHTS / f"{arm}.pkl" for arm in ARMS}
    model_hashes = {arm: digest(path) for arm, path in paths.items()}
    for arm, path in paths.items():
        receipt = json.loads((OUTPUT / f"{arm}.json").read_bytes())
        if receipt["arm"] != arm or receipt["files"][path.name] != model_hashes[arm]:
            raise ValueError(f"Wrong registered {arm} weights")
        for bound in ("ilm/visual_lm/event_arguments.py", "scripts/read_event_arguments.py",
                      "scripts/etym/prepare_event_arguments.py", preparation.relative_to(ROOT).as_posix()):
            if digest(ROOT / bound) != receipt["input_hashes"][bound]:
                raise ValueError(f"{arm} fit binding differs for {bound}")
    readers = {arm: ArgumentReader.load(path) for arm, path in paths.items()}
    if any(reader.geometry != (arm == "geometry") for arm, reader in readers.items()):
        raise ValueError("Restored reader arm differs from its registered identity")
    if any(digest(paths[arm]) != model_hashes[arm] for arm in ARMS):
        raise ValueError("Weights changed while loading the registered readers")
    return readers, model_hashes, preparation_sha


def run():
    from scripts.etym.prepare_event_arguments import DATA, samples

    if digest(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Changed historical transfer protocol")
    readers, model_hashes, preparation_sha = registered_readers()
    preparation = json.loads((OUTPUT / "preparation.json").read_bytes())
    split_sha = digest(DATA / "PUD.zip")
    if split_sha != preparation["archives_sha256"]["PUD"]:
        raise ValueError("Changed registered PUD raster archive")
    lock = os.open(OUTPUT, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT / "specimens.json").exists():
            raise FileExistsError(OUTPUT / "specimens.json")
        with TemporaryDirectory(dir=OUTPUT) as temp:
            stage = Path(temp)
            archive = stage / "specimens.zip"
            with ZipFile(archive, "x") as z:
                images = Images(z)
                tiles, provenance = registered_tiles(images)
                cases, skipped = evaluate(samples("PUD"), tiles, readers, images)
            with ZipFile(archive) as z:
                names = z.namelist()
                if len(names) != len(images.saved) or any(n != published.sha(z.read(n)) + ".png" for n in names):
                    raise ValueError("Archived PNG failed readback")
            record = dict(
                protocol_sha256=PROTOCOL_SHA, published_specimen_record_sha256=SPECIMEN_SHA,
                parquet=published.PARQUET.relative_to(ROOT).as_posix(), parquet_sha256=published.PARQUET_SHA,
                specimens=provenance, specimen_credit="Guan et al., EVOBC. CC BY-NC-SA 4.0.",
                event_source="scripts.etym.prepare_event_arguments.samples('PUD'), release order",
                pud=preparation["sources"]["PUD/en_pud-ud-test.conllu"],
                pud_archive_sha256=split_sha, preparation_sha256=preparation_sha,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                role_order=list(ROLES), assignment={"actor_yan": ["言", "中"], "actor_zhong": ["中", "言"]},
                model_sha256=model_hashes,
                code_sha256={p: digest(ROOT / p) for p in (
                    "scripts/evaluate_event_specimens.py", "scripts/evaluate_span_specimens.py",
                    "scripts/etym/prepare_event_arguments.py", "scripts/read_event_arguments.py",
                    "ilm/visual_lm/event_arguments.py", "ilm/visual_lm/natural_reason.py",
                )},
                cap=CAP, examined=len(cases) + sum(skipped.values()), eligible_retained=len(cases),
                excluded_first_reason=skipped, summary=summarize(cases), cases=cases,
                archive_sha256=digest(archive), archive_pngs=len(images.saved),
            )
            result = stage / "specimens.json"
            result.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            # The JSON is the completion marker. Recover a matching archive from an interrupted publication.
            destination = OUTPUT / archive.name
            if destination.exists():
                if digest(destination) != record["archive_sha256"]:
                    raise FileExistsError(destination)
            else:
                os.link(archive, destination)
            os.link(result, OUTPUT / result.name)
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True, help="Open the held evaluation after release")
    parser.parse_args()
    run()
