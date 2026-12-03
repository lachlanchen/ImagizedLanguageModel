"""Fit the opening-choice writer once, freeze source-only emissions, then score exact ink."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import random
import secrets
import signal
import subprocess
import json
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
from zipfile import ZipFile, ZipInfo

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"

from PIL import Image
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.evaluate_visual_clause_split import Readback, groups_from_png
from scripts.fit_visual_spans import Images
from scripts.natural_reason_data import runs, word
from scripts.read_event_arguments import ink_png
from scripts.train_discourse_twins import single_owner
from scripts.train_visual_clause_splice import (
    BAND,
    BAND_CREDIT,
    BOUNDARY,
    HELD,
    MASKED,
    ROOT,
    TRAIN,
    WIKI,
    native_scores,
    peak_rss,
    publish,
)
from scripts.write_visual_clause_splice import DEFAULT as OLD_SPLICE, source_words


PUBLIC = ROOT / "references/evidence/opening_choice"
WORK = ROOT / "artifacts/visual_opening_choice_runner"
WEIGHTS = ROOT / "models/visual_opening_choice/model.pkl"
PROTOCOL = ROOT / "references/visual_opening_choice_protocol.md"
REGISTERED = "03a77e8e861bd5a48dab7d8d41ff4b3d33e3869df8eddbd2aabe65f5aaa85264"
SPEC = ROOT / "references/visual_opening_choice_estimator.md"
PREPARATION = PUBLIC / "data/preparation.json"
BANK = ROOT / "references/evidence/clause_opening_availability/bank.json"
OLD_FIT = ROOT / "references/evidence/clause_splice/fit.json"
BOUNDARY_FIT = ROOT / "references/evidence/visual_clause_boundary/fit.json"
ARMS = ("choice", "no_bank", "splice", "boundary")
FROZEN_FILES = ("answers.zip", "predictions.json", "panel_images.zip", "panel.json")


def sealed(revision, paths):
    """Require the committed version of every producer-owned input at the named revision."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT, check=True
    )
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        blob = subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=ROOT)
        require(sha256(blob).hexdigest() == sha(path), f"Unsealed input {rel}")
    return commit


def input_bindings(estimator_commit, data_commit):
    from ilm.visual_lm import opening_choice
    from scripts.etym import prepare_opening_choice as data

    require(sha(PROTOCOL) == REGISTERED, "Opening-choice registration changed")
    estimator = [
        SPEC,
        Path(opening_choice.__file__),
        ROOT / "scripts/write_visual_opening_choice.py",
    ]
    preparation = [
        PREPARATION,
        Path(data.__file__),
        PUBLIC / "data/test.locators.jsonl.gz",
    ]
    commits = dict(
        estimator=sealed(estimator_commit, estimator),
        data=sealed(data_commit, preparation),
    )
    prep = read(PREPARATION)
    old = read(OLD_FIT)
    boundary = read(BOUNDARY_FIT)
    bank_receipt = ROOT / "references/evidence/clause_opening_availability/result.json"
    require(
        sha(BANK) == read(bank_receipt)["bank_sha256"]
        and len(read(BANK)["entries"]) == 256,
        "Wrong registered bank",
    )
    pins = {
        OLD_SPLICE: old["weights"],
        BAND: old["band"]["source"],
        BOUNDARY / "boundary.safetensors": boundary["weights"],
        BOUNDARY / "operations.zip": boundary["literal_bank"],
        BOUNDARY / "config.json": boundary["model_config"],
    }
    for part in ("sources", "targets"):
        path = ROOT / f"artifacts/clause_splice/data/train.{part}.zip"
        pins[path] = old["bindings"][str(path.relative_to(ROOT))]
    # The target bank remains closed until the whole source freeze is sealed.
    require(
        prep["protocol_sha256"] == REGISTERED
        and prep["audit"]["raw_rows"] == HELD
        and prep["audit"]["source_png_roundtrips"] == HELD
        and prep["audit"]["native_target_sentences"] == 2 * HELD,
        "Incomplete preparation audit",
    )
    require(
        prep["operator_sha256"] == sha(Path(data.__file__))
        and prep["locators_sha256"] == sha(preparation[-1]),
        "Changed data operator or test roster",
    )
    for name in ("test.sources.zip", data.PNGS, data.SPELLINGS):
        pins[data.DATA / name] = prep["files_sha256"][name]
    pins.update({ROOT / path: h for path, h in prep["renderer_sha256"].items()})
    for path, expected in pins.items():
        require(sha(path) == expected, f"Changed bound input {path.name}")
    code = [
        "ilm/visual_lm/clause_splice.py",
        "ilm/visual_lm/clause_boundary.py",
        "ilm/visual_lm/clause_split.py",
        "ilm/visual_lm/event_arguments.py",
        "ilm/visual_lm/subject_route.py",
        "scripts/train_visual_clause_splice.py",
        "scripts/write_visual_clause_splice.py",
        "scripts/evaluate_visual_clause_split.py",
        "scripts/etym/prepare_clause_splice.py",
        "scripts/natural_reason_data.py",
        "ilm/visual_lm/natural_reason.py",
        "ilm/visual_lm/grounded_ink.py",
        "scripts/fit_visual_spans.py",
    ]
    paths = [
        PROTOCOL,
        BANK,
        bank_receipt,
        OLD_FIT,
        BOUNDARY_FIT,
        Path(__file__).resolve(),
        *estimator,
        *preparation,
        *pins,
        *(ROOT / f for f in code),
    ]
    return dict(
        commits=commits, sha256={str(p.relative_to(ROOT)): sha(p) for p in paths}
    )


@contextmanager
def fit_guard():
    start = monotonic()

    def check(*_):
        require(peak_rss() <= 6 << 30, "Fit exceeded the 6 GiB RSS ceiling")
        if monotonic() - start > 2700:
            raise TimeoutError("Fit exceeded the 45-minute wall limit")

    previous = signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, 1, 1)
    try:
        yield
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def checkpoint(writer_class, samples, bound, band, *, preparation_seconds=0.0):
    folder = WORK / "checkpoint"
    if folder.exists():
        meta = read(folder / "training.json")
        require(
            meta["bindings"] == bound and sha(folder / "model.pkl") == meta["weights"],
            "Saved production fit changed",
        )
        return folder, meta
    # Leave the start record if the sole authorized production call is interrupted.
    marker = WORK / "production_started.json"
    with marker.open("x") as f:
        json.dump(dict(pid=os.getpid(), started_ns=time_ns(), bindings=bound), f)
    ids = set()
    ordered = sha256()

    def training():
        for case, source, targets in samples("train"):
            require(
                case not in ids and source != band and len(targets) == 2,
                "Invalid training roster",
            )
            ids.add(case)
            ordered.update(case.encode() + b"\n")
            yield case, source, targets

    start = monotonic()
    with fit_guard():
        model = writer_class.fit(training(), period=word("."))
    seconds, rss = monotonic() - start, peak_rss()
    folder.mkdir()
    model.save(folder / "model.pkl")
    require(len(ids) == TRAIN, "Incomplete training iterator")
    meta = dict(
        bindings=bound,
        training=len(ids),
        training_id_sha256=ordered.hexdigest(),
        weights=sha(folder / "model.pkl"),
        model_bytes=(folder / "model.pkl").stat().st_size,
        supervision=model.metadata["supervision"],
        fit_seconds=seconds,
        input_verification_seconds=preparation_seconds,
        model_metadata=model.metadata,
        fit_peak_rss_bytes=rss,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        training_pid=os.getpid(),
    )
    save(folder / "training.json", meta)
    print(f"Fitted weights frozen: {folder}/model.pkl", flush=True)
    return folder, meta


def band_input():
    frozen = read(OLD_FIT)["band"]
    require(sha(BAND) == frozen["source"], "Band source PNG drift")
    with Image.open(BAND) as image:
        words = source_words(image)
    require(
        tuple(runs(frozen["source_text"])) == words, "Band source transcription drift"
    )
    return frozen["id"], words, frozen["source_text"], BAND.read_bytes()


def source_rows(data):
    with ZipFile(data.DATA / data.PNGS) as pages:
        for (sid, words), (text_id, text) in zip(
            data.inputs("test"), data.source_texts("test"), strict=True
        ):
            require(sid == text_id, "Source-only spellings differ in release order")
            raster = ink_png(picture(words))
            blob = pages.read(sha256(raster).hexdigest() + ".png")
            require(blob == raster, "Prepared native source PNG differs from word bank")
            yield sid, words, text, blob


def writers(weight_path):
    from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
    from ilm.visual_lm.clause_splice import ClauseSpliceWriter
    from ilm.visual_lm.opening_choice import OpeningChoiceWriter

    candidate = OpeningChoiceWriter.load(weight_path)
    splice = ClauseSpliceWriter.load(OLD_SPLICE)
    boundary = ClauseBoundaryWriter(BOUNDARY, "learned")

    def infer(page):
        words = source_words(page)
        boundaries = None
        for arm in ("choice", "no_bank"):
            bank = arm == "choice"
            groups = candidate.write(words, bank=bank)
            plan = candidate.plan(words, bank=bank)
            pair = plan["cut"], plan["resume"]
            if bank:
                boundaries = pair
            else:
                require(
                    pair == boundaries and plan["action"] != "bank",
                    "Bank-disabled control changed its boundaries or used a bank entry",
                )
            if plan["action"] == "identity":
                require(groups == (words,), "Abstention changed the source")
            else:
                cut, resume = pair
                opening = ()
                if plan["action"] == "bank":
                    opening = candidate.bank[plan["bank_index"]]
                elif plan["action"] == "copy":
                    opening = words[plan["start"] : plan["end"]]
                else:
                    require(
                        plan["action"] == "empty", "Unknown predicted opening action"
                    )
                require(
                    groups
                    == (words[:cut] + (candidate.period,), opening + words[resume:]),
                    "Emitted groups differ from the restored plan",
                )
            yield arm, groups, plan
        yield "splice", splice.write(words), list(splice.plan(words))
        groups, decision = boundary.answer(page)
        yield "boundary", groups, decision

    return infer


def emit(sid, words, text, blob, infer, images, decoder):
    with Image.open(BytesIO(blob)) as page:
        source = images.add(page)
        require(
            source == sha256(blob).hexdigest(),
            "Source publication changed the prepared PNG",
        )
        require(
            source_words(page) == words == tuple(runs(text)),
            "Source ink or spelling differs",
        )
        row = dict(id=sid, source=source, source_text=text, arms={})
        for arm, groups, decision in infer(page):
            groups = tuple(map(tuple, groups))
            token = images.add(render_answer(groups))
            actual = tuple(
                map(tuple, groups_from_png(images.archive.read(token + ".png")))
            )
            require(
                actual == groups and len(actual) in (1, 2),
                f"Native emission drift: {sid}/{arm}",
            )
            transcription = decoder.decode(actual, text)
            row["arms"][arm] = dict(
                image=token,
                groups=len(actual),
                text=transcription,
                decision=decision,
                id=None,
            )
    require(tuple(row["arms"]) == ARMS, "Four production arms required")
    return row


def masked_panel(rows):
    by_pair = {}
    for row in rows:
        for record in row["arms"].values():
            key = row["source"], record["image"]
            if key not in by_pair:
                by_pair[key] = dict(
                    id=secrets.token_hex(32),
                    source=dict(text=row["source_text"], png=key[0] + ".png"),
                    answer=dict(groups=record["text"], png=key[1] + ".png"),
                )
            record["id"] = by_pair[key]["id"]
    panel = list(by_pair.values())
    require(len({entry["id"] for entry in panel}) == len(panel), "Opaque ID collision")
    random.SystemRandom().shuffle(panel)
    return panel


def panel_archive(stage, panel, source):
    names = sorted({ent[k]["png"] for ent in panel for k in ("source", "answer")})
    with ZipFile(stage / "panel_images.zip", "x") as z:
        z.comment = WIKI.encode()
        for name in names:
            blob = source.read(name)
            require(
                sha256(blob).hexdigest() + ".png" == name,
                "Panel PNG differs from emission",
            )
            z.writestr(ZipInfo(name), blob)


def verified_files(folder, marker):
    record = read(folder / marker)
    for name, expected in record["files"].items():
        require(sha(folder / name) == expected, f"Changed {marker} file {name}")
    return record


def freeze(data, folder, training, band):
    frozen = WORK / "source_freeze"
    if not frozen.exists():
        with TemporaryDirectory(dir=WORK) as td:
            stage = Path(td) / "freeze"
            stage.mkdir()
            start = monotonic()
            infer = writers(folder / "model.pkl")
            entries = list(source_rows(data))
            ids = {entry[0] for entry in entries}
            require(
                len(entries) == len(ids) == HELD and band[0] not in ids,
                "Incomplete held source roster",
            )
            bank_words = [" ".join(e["first_spelling"]) for e in read(BANK)["entries"]]
            decoder = Readback(
                [dict(text=s) for s in [*(e[2] for e in entries), band[2], *bank_words]]
            )
            with ZipFile(stage / "answers.zip", "x") as archive:
                archive.comment = (WIKI + " " + BAND_CREDIT).encode()
                images = Images(archive)
                rows = [emit(*entry, infer, images, decoder) for entry in entries]
                band_row = emit(*band, infer, images, decoder)
                old_band = read(OLD_FIT)["band"]
                for arm, old_arm in (("splice", "copy"), ("boundary", "boundary")):
                    require(
                        band_row["arms"][arm]["image"]
                        == old_band["arms"][old_arm]["image"],
                        f"Historical band replay differs for {arm}",
                    )
                panel = masked_panel(rows[:MASKED])
                panel_archive(stage, panel, archive)
            save(stage / "panel.json", panel)
            save(stage / "predictions.json", dict(held=rows, band=band_row))
            record = dict(
                stage="source-only emissions",
                weights=training["weights"],
                bindings=training["bindings"],
                held=HELD,
                band=1,
                arms=list(ARMS),
                calls=(HELD + 1) * len(ARMS),
                masked_sources=MASKED,
                masked_distinct=len(panel),
                frozen_ns=time_ns(),
                inference_and_freeze_seconds=monotonic() - start,
                files={name: sha(stage / name) for name in FROZEN_FILES},
            )
            save(stage / "source_freeze.json", record)
            stage.rename(frozen)
    record = verified_files(frozen, "source_freeze.json")
    require(
        record["weights"] == training["weights"]
        and record["bindings"] == training["bindings"],
        "Wrong source freeze for fitted writer",
    )
    for name in (
        "answers.zip",
        "predictions.json",
        "panel_images.zip",
        "source_freeze.json",
        "panel.json",
    ):
        publish(frozen / name, PUBLIC / name)
    print(
        f"All {record['calls']} emissions frozen. Blind panel: {PUBLIC/'panel.json'}",
        flush=True,
    )
    return record


def score(targets, ledger, sources, references):
    """Score only the already frozen native PNGs; targets is a separately opened iterator."""
    totals = {arm: Counter(first=0, second=0, joint=0, single_group=0) for arm in ARMS}
    paired = {arm: Counter(both=0, gain=0, loss=0, neither=0) for arm in ARMS[1:]}
    changed = Counter(dict.fromkeys(ARMS[1:], 0))
    for row, (sid, target) in zip(ledger, targets, strict=True):
        require(
            row["id"] == sid and len(target) == 2,
            "Held target roster differs from frozen output",
        )
        row["reference_image"] = references.add(render_answer(target))
        for arm in ARMS:
            rec = row["arms"][arm]
            blob = sources.read(rec["image"] + ".png")
            require(sha256(blob).hexdigest() == rec["image"], "Scored PNG changed")
            actual = tuple(map(tuple, groups_from_png(blob)))
            scores = native_scores(actual, target)
            rec.update(scores)
            totals[arm].update(scores)
            totals[arm]["single_group"] += len(actual) == 1
        full = row["arms"]["choice"]
        for arm, counts in paired.items():
            other = row["arms"][arm]
            changed[arm] += other["image"] != full["image"]
            pair = {
                (True, True): "both",
                (True, False): "gain",
                (False, True): "loss",
                (False, False): "neither",
            }
            counts[pair[full["joint"], other["joint"]]] += 1
    return dict(exact=totals, paired_joint_vs_choice=paired, changed_vs_choice=changed)


def release(data, checkpoint_dir, training, frozen):
    start = monotonic()
    # This is the first access to the fresh target bank in this runner.
    target_path = ROOT / "artifacts/opening_choice/data/test.targets.zip"
    target_hash = read(PREPARATION)["files_sha256"]["test.targets.zip"]
    require(sha(target_path) == target_hash, "Held target bank differs")
    ledger = read(PUBLIC / "predictions.json")
    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td)
        with ZipFile(PUBLIC / "answers.zip") as answers, ZipFile(
            stage / "references.zip", "x"
        ) as ref:
            ref.comment = WIKI.encode()
            scores = score(data.targets("test"), ledger["held"], answers, Images(ref))
        save(stage / "emissions.json", ledger["held"])
        for name in ("references.zip", "emissions.json"):
            publish(stage / name, PUBLIC / name)
        publish(checkpoint_dir / "model.pkl", WEIGHTS)
        files = {
            **frozen["files"],
            **{
                name: sha(PUBLIC / name)
                for name in ("emissions.json", "references.zip", "source_freeze.json")
            },
        }
        fit = dict(
            **training,
            **scores,
            files=files,
            band=ledger["band"],
            arms=list(ARMS),
            held=HELD,
            masked_sources=MASKED,
            masked_distinct=frozen["masked_distinct"],
            arm_mapping="emissions.json",
            masked_material=["panel.json", "panel_images.zip"],
            cpu_cores=len(os.sched_getaffinity(0)),
            target_bank_sha256=target_hash,
            source_freeze_ns=frozen["frozen_ns"],
            source_inference_and_freeze_seconds=frozen["inference_and_freeze_seconds"],
            scoring_and_release_seconds=monotonic() - start,
            peak_rss_bytes=peak_rss(),
            attribution=dict(wikisplit=WIKI, band=BAND_CREDIT),
        )
        save(stage / "fit.json", fit)
        publish(stage / "fit.json", PUBLIC / "fit.json")


def run(estimator_commit, data_commit):
    import torch
    from ilm.visual_lm.opening_choice import OpeningChoiceWriter
    from scripts.etym import prepare_opening_choice as data

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(len(os.sched_getaffinity(0)) == 1, "Production requires one CPU")
    start = monotonic()
    bound = input_bindings(estimator_commit, data_commit)
    if (PUBLIC / "fit.json").exists():
        fit = verified_files(PUBLIC, "fit.json")
        require(
            fit["bindings"] == bound and sha(WEIGHTS) == fit["weights"],
            "Completed fit binding differs",
        )
        return
    band = band_input()
    print(f"Inputs verified in {monotonic()-start:.2f}s", flush=True)
    folder, training = checkpoint(
        OpeningChoiceWriter,
        data.samples,
        bound,
        band[1],
        preparation_seconds=monotonic() - start,
    )
    frozen = freeze(data, folder, training, band)
    release(data, folder, training, frozen)
    print(f"Published {PUBLIC/'fit.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator-commit", required=True)
    parser.add_argument("--data-commit", required=True)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "fit.lock"):
        run(args.estimator_commit, args.data_commit)
