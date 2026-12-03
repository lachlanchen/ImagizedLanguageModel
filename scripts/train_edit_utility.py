"""Calibrate one edit-utility policy and freeze six outputs before fresh reference scoring."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import islice
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.edit_utility import EditUtility, proposals
from ilm.visual_lm.standalone_page import (
    DEFAULT_MODEL,
    ORDER,
    answer_image,
    pack,
    unpack,
)
from scripts.etym import prepare_decontext as data
from scripts.prepare_edit_utility_roster import (
    MANIFEST,
    MANIFEST_HASH,
    PROTOCOL,
    PROTOCOL_HASH,
    ROSTER,
)
from scripts.train_context_span_writer import OLD_SHA, file_hash, read_page, require
from scripts.train_standalone_sentence import (
    ROOT,
    png,
    save,
    sequence_hash,
    source_page,
)
from scripts.write_context_span_writer import MODEL as POINTER, restore
from scripts.write_edit_utility import MODEL

WORK = ROOT / "artifacts/edit_utility"
ROSTER_HASH = "b633ea912433e4efa8e82862655e683fa0cb5181fced7b856d8e527e675d6ba6"
POINTER_HASH = "1b4588216958a0ac24c4ba0b8c35bc8346cc3d09088b9bb1e1b75c3647f84fe1"
STUDIES = (
    (
        "standalone_reviewed_sentence",
        "standalone_reviewed_sentence",
        "pixels_sha256",
        "8d897ff53f5ad349d82eac9ee6b2087619fed4d520df54159f6bb3b0babd6f37",
    ),
    (
        "context_span_writer",
        "context_span_writer/neural",
        "neural_pixels_sha256",
        "d61a64effe6f4f22600e7a584a35154e17d65d77562dc2c9a2cb07dc2131dde2",
    ),
)
ARMS = ("full", "restricted", "pointer", "identity", "old", "exchanged")


def bindings():
    paths = {
        "roster_sha256": (ROSTER, ROSTER_HASH),
        "protocol_sha256": (PROTOCOL, PROTOCOL_HASH),
        "dev_manifest_sha256": (MANIFEST, MANIFEST_HASH),
        "pointer_weights_sha256": (POINTER, POINTER_HASH),
        "old_weights_sha256": (DEFAULT_MODEL, OLD_SHA),
        "model_code_sha256": (
            ROOT / "ilm/visual_lm/edit_utility.py",
            "9e0a57de987c4be64d8a4aa52b25cf4d073a8335c3a9284327d0f0204fb289ca",
        ),
        "cli_sha256": (
            ROOT / "scripts/write_edit_utility.py",
            "6415440949c972a000b9753723df95a7e60643a91ff5ebb03de562bdf83e1d10",
        ),
    }
    for tag, (path, expected) in paths.items():
        require(file_hash(path) == expected, "Binding mismatch: " + tag)
    return {
        **{k: sha for k, (_, sha) in paths.items()},
        "source_builder_sha256": file_hash(Path(data.__file__)),
        "runner_sha256": file_hash(Path(__file__)),
    }


def calibrate_pages(net, roster):
    records, matrix = [], []
    for block, (study, work, pixel_key, score_hash) in enumerate(STUDIES):
        score_path = ROOT / "references/evidence" / study / "score.json"
        require(file_hash(score_path) == score_hash, "Changed calibration score")
        score = json.loads(score_path.read_bytes())
        archive = ROOT / "artifacts" / work / "pixels.zip"
        require(
            file_hash(archive) == score[pixel_key], "Changed calibration source archive"
        )
        with ZipFile(archive) as z:
            for i, (case, loc) in enumerate(
                zip(
                    score["cases"], roster[block * 256 : (block + 1) * 256], strict=True
                )
            ):
                require(
                    case["id"] == loc["id"]
                    and loc["manifest_index"] == block * 256 + i,
                    "Wrong calibration page",
                )
                targets = {
                    r["sequence_sha256"]
                    for r in case["targets"]
                    if r["sequence_sha256"] is not None
                }
                r = dict(
                    id=loc["id"],
                    component=loc["component"],
                    manifest_index=loc["manifest_index"],
                    target_surfaces=sorted(targets),
                    unrenderable_target_strings=sum(
                        t["sequence_sha256"] is None for t in case["targets"]
                    ),
                )
                records.append(r)
                if case["status"] != "ok":
                    require(
                        case["status"] == "unrenderable" and case["reason"],
                        "Unexpected page status",
                    )
                    r.update(excluded="unrenderable_source", reason=case["reason"])
                    continue
                if not targets:
                    r["excluded"] = (
                        "no_renderable_reference"
                        if case["targets"]
                        else "no_feasible_reference"
                    )
                    continue
                raw = z.read(f"{i:03d}/source.png")
                require(
                    sha256(raw).hexdigest() == case["source_sha256"],
                    "Wrong calibration source PNG",
                )
                with Image.open(BytesIO(raw)) as img:
                    page, palette = unpack(img)
                choices = proposals(net, page, palette)
                ids = [sequence_hash(c) for c in choices.candidates]
                require(
                    ids[0] == case["sequence_sha256"]["identity"]
                    and len(set(ids)) == len(ids),
                    "Invalid candidate or anchor",
                )
                if block == 1:
                    require(
                        sequence_hash(sorted(ids)) == case["shortlist_sha256"]
                        and sequence_hash(choices.winner)
                        == case["sequence_sha256"]["trained"],
                        "Pointer replay differs",
                    )
                r.update(
                    source_sha256=case["source_sha256"],
                    candidates=ids,
                    accepts_keep=ids[0] in targets,
                )
                if len(ids) == 1:
                    r["excluded"] = "no_nonidentity_candidate"
                    continue
                r["labels"] = [
                    int(h in targets) - int(r["accepts_keep"]) for h in ids[1:]
                ]
                r["no_candidate_matches"] = targets.isdisjoint(ids)
                matrix.append(choices.features[1:])
    require(len(records) == len(roster) == 512, "Incomplete calibration")
    return records, matrix


def design(records, matrices):
    included = [r for r in records if "excluded" not in r]
    component_counts = Counter(r["component"] for r in included)
    require(
        bool(included) and len(matrices) == len(included), "Empty or misaligned design"
    )
    weights = []
    masses = defaultdict(list)
    for features, r in zip(matrices, included, strict=True):
        n = len(r["labels"])
        require(n == len(features) and n > 0, "Incorrect feature or label count")
        page_weight = 1 / (len(component_counts) * component_counts[r["component"]])
        w = page_weight / n
        r.update(
            component_pages=component_counts[r["component"]],
            page_weight=page_weight,
            candidate_weight=w,
        )
        weights.extend([w] * n)
        masses[r["component"]].append(w * n)
    require(
        all(
            math.isclose(math.fsum(ws), 1 / len(masses), rel_tol=1e-12)
            for ws in masses.values()
        )
        and math.isclose(math.fsum(weights), 1.0, rel_tol=1e-12),
        "Unequal component masses",
    )
    y = np.asarray([y for r in included for y in r["labels"]], dtype=np.float64)
    return np.concatenate(matrices), y, np.asarray(weights, dtype=np.float64)


def fit_once(net, roster, stage, pins):
    started = monotonic()
    records, matrices = calibrate_pages(net, roster)
    X, y, w = design(records, matrices)
    model = EditUtility.fit(X, y, w)
    model.save(stage / "model.npz")
    restored = EditUtility.load(stage / "model.npz")
    require(
        np.array_equal(restored.coef, model.coef)
        and np.array_equal(restored.mean, model.mean)
        and np.array_equal(restored.scale, model.scale)
        and restored.intercept == model.intercept,
        "Utility coefficient restore failed",
    )
    used = [r for r in records if "excluded" not in r]
    receipt = dict(
        **pins,
        weights_sha256=file_hash(stage / "model.npz"),
        calibration_scores={s: h for s, _, _, h in STUDIES},
        calibration_pages=len(records),
        calibration_components=len({r["component"] for r in records}),
        included_pages=len(used),
        included_components=len({r["component"] for r in used}),
        excluded=dict(Counter(r["excluded"] for r in records if "excluded" in r)),
        included_no_candidate_matches=sum(r["no_candidate_matches"] for r in used),
        feature_count=X.shape[1],
        candidate_examples=len(X),
        weight_sum=math.fsum(w),
        signed_labels={int(k): v for k, v in Counter(y).items()},
        seconds=monotonic() - started,
        cases=records,
    )
    save(stage / "fit.json", receipt)


def ensure_fit(net, roster, pins):
    ready = WORK / ".fit-ready"
    final = WORK / "fit.json"
    if not ready.exists() and not final.exists():
        require(not MODEL.exists(), "Existing utility weights lack their fit receipt")
        with TemporaryDirectory(dir=WORK) as tmp:
            stage = Path(tmp) / "fit"
            stage.mkdir()
            fit_once(net, roster, stage, pins)
            stage.rename(ready)
    if ready.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        if (ready / "model.npz").exists():
            require(not MODEL.exists(), "Conflicting utility weights")
            (ready / "model.npz").rename(MODEL)
        if (ready / "fit.json").exists():
            require(not final.exists(), "Conflicting fit receipts")
            (ready / "fit.json").rename(final)
        ready.rmdir()
    receipt = json.loads(final.read_bytes())
    require(
        file_hash(MODEL) == receipt["weights_sha256"]
        and all(receipt[k] == v for k, v in pins.items()),
        "Existing fit has different state or inputs",
    )
    return receipt


def source_rows(inputs, fresh):
    positions = {r["manifest_index"]: r for r in fresh}
    rows = []
    for i, src in enumerate(islice(inputs, max(positions) + 1)):
        if i not in positions:
            continue
        loc = positions[i]
        require(
            loc["id"] == src["id"]
            and loc["article_sha256"] == data.h(data.title_key(src["title"]))
            and loc["paragraph_sha256"] == data.h(src["paragraph"])
            and loc["sentence_sha256"] == data.h(src["sentence"]),
            "Unexpected fresh source identity",
        )
        rows.append(src)
    require(len(rows) == len(fresh), "Missing selected source")
    return rows


def decisions(reg, batch):
    seq = batch.candidates
    scores = reg.scores(batch)
    pointer = seq.index(batch.winner)
    full = seq.index(reg.choose(batch))
    restricted = seq.index(reg.choose(batch, restricted=True))
    require(
        pointer == int(np.argmax(batch.logp))
        and full == int(np.argmax(scores))
        and restricted == (pointer if scores[pointer] > 0 else 0)
        and scores[0] == 0
        and np.isfinite(scores).all()
        and np.isfinite(batch.logp).all(),
        "Unexpected scores or decision rule",
    )
    return dict(
        candidates=seq,
        sequence_sha256=[sequence_hash(c) for c in seq],
        logp=batch.logp.tolist(),
        utility=scores.tolist(),
        pointer_index=pointer,
        full_index=full,
        restricted_index=restricted,
    )


@torch.inference_mode()
def generate(net, reg, old, literals, panel, roster, stage):
    cases = []
    with ZipFile(stage / "pixels.zip", "w") as archive:
        for i, (src, loc) in enumerate(zip(panel, roster, strict=True)):
            case = {k: loc[k] for k in ("id", "component", "manifest_index")}
            require(case["id"] == src["id"], "Incorrect fresh source order")
            cases.append(case)
            try:
                img = source_page(src)
                unpack(img)
            except ValueError as e:
                case.update(status="unrenderable", reason=str(e))
                continue
            raw = png(img)
            member = f"{i:03d}/source.png"
            archive.writestr(member, raw)
            case.update(
                status="ok", source=member, source_sha256=sha256(raw).hexdigest()
            )
        for i, case in enumerate(cases):
            if case["status"] != "ok":
                continue
            j = next(
                (
                    k
                    for step in range(1, len(cases))
                    if cases[k := (i + step) % len(cases)]["status"] == "ok"
                    and cases[k]["component"] != case["component"]
                ),
                None,
            )
            require(j is not None, "No eligible context donor")
            page, ink = read_page(archive, case["source"])
            donor, donor_ink = read_page(archive, cases[j]["source"])
            swapped = page.with_context(donor)
            merged = ink | donor_ink
            swap = png(
                pack({f: [merged[w] for w in getattr(swapped, f)] for f in ORDER})
            )
            sm = f"{i:03d}/exchanged_source.png"
            archive.writestr(sm, swap)
            other, other_ink = read_page(archive, sm)
            require(other == swapped, "Exchanged input lost word images")
            native = decisions(reg, proposals(net, page, ink))
            exchange = decisions(reg, proposals(net, other, other_ink))
            case.update(
                donor_id=cases[j]["id"],
                exchanged_source=sm,
                exchanged_source_sha256=sha256(swap).hexdigest(),
                proposals=dict(original=native, exchanged=exchange),
                arms={},
            )
            old_seq, _ = old.write(page)
            words = dict(
                full=native["candidates"][native["full_index"]],
                restricted=native["candidates"][native["restricted_index"]],
                pointer=native["candidates"][native["pointer_index"]],
                identity=page.sentence,
                old=old_seq,
                exchanged=exchange["candidates"][exchange["full_index"]],
            )
            for name in ARMS:
                raw = png(
                    answer_image(
                        words[name],
                        other_ink if name == "exchanged" else ink,
                        literals if name == "old" else {},
                    )
                )
                member = f"{i:03d}/{name}.png"
                archive.writestr(member, raw)
                case["arms"][name] = dict(
                    sequence=words[name], image=member, sha256=sha256(raw).hexdigest()
                )
    return cases


def replay(stage, cases, model_path, pointer_path):
    first = next(c for c in cases if c["status"] == "ok")
    with TemporaryDirectory(dir=stage) as tmp, ZipFile(stage / "pixels.zip") as z:
        src, dst = Path(tmp) / "source.png", Path(tmp) / "answer.png"
        src.write_bytes(z.read(first["source"]))
        for name in ("full", "restricted"):
            args = [
                sys.executable,
                "-m",
                "scripts.write_edit_utility",
                "--page",
                str(src),
                "--output",
                str(dst),
                "--pointer",
                str(pointer_path),
                "--model",
                str(model_path),
            ]
            if name == "restricted":
                args.append("--restricted")
            subprocess.run(args, cwd=ROOT, check=True)
            require(
                dst.read_bytes() == z.read(first["arms"][name]["image"]),
                "Restored CLI replay failed for " + name,
            )
    return dict(
        id=first["id"],
        source_sha256=first["source_sha256"],
        byte_exact=True,
        output_sha256={
            name: first["arms"][name]["sha256"] for name in ("full", "restricted")
        },
    )


def publish(work):
    ready = work / ".ready"
    if ready.exists():
        for name in ("pixels.zip", "emissions.json", "replay.json", "freeze.json"):
            if (ready / name).exists():
                require(not (work / name).exists(), "Conflicting sealed output " + name)
                (ready / name).rename(work / name)
        ready.rmdir()
    receipt = json.loads((work / "freeze.json").read_bytes())
    for name, expected in receipt["files"].items():
        require(file_hash(work / name) == expected, "Altered sealed output " + name)
    return receipt


def run():
    require(len(os.sched_getaffinity(0)) == 1, "Run on one CPU core")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = bindings()
        roster = json.loads(ROSTER.read_bytes())
        net = restore(POINTER)
        fit = ensure_fit(net, roster["calibration"], pins)
        bindings_with_state = dict(**pins, weights_sha256=fit["weights_sha256"])
        if not (WORK / "freeze.json").exists() and not (WORK / ".ready").exists():
            started = monotonic()
            panel = source_rows(data.inputs("dev"), roster["fresh"])
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp) / "packet"
                stage.mkdir()
                cases = generate(
                    net,
                    EditUtility.load(MODEL),
                    *joblib.load(DEFAULT_MODEL),
                    panel,
                    roster["fresh"],
                    stage,
                )
                save(stage / "replay.json", replay(stage, cases, MODEL, POINTER))
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                elapsed = monotonic() - started
                require(
                    fit["seconds"] + elapsed <= 2700 and rss < 6 * 1024**2,
                    "Resource limit exceeded",
                )
                save(
                    stage / "emissions.json",
                    dict(
                        **bindings_with_state,
                        cases=cases,
                        pixels_sha256=file_hash(stage / "pixels.zip"),
                        generation_seconds=elapsed,
                        peak_rss_kib=rss,
                    ),
                )
                files = {
                    name: file_hash(stage / name)
                    for name in ("emissions.json", "pixels.zip", "replay.json")
                }
                save(
                    stage / "freeze.json",
                    dict(
                        **bindings_with_state,
                        files=dict(files, **{"fit.json": file_hash(WORK / "fit.json")}),
                    ),
                )
                stage.rename(WORK / ".ready")
        freeze = publish(WORK)
        require(
            all(freeze.get(k) == v for k, v in bindings_with_state.items()),
            "Unexpected frozen weights or protocol",
        )
        print("Joint freeze SHA-256", file_hash(WORK / "freeze.json"), flush=True)


if __name__ == "__main__":
    run()
