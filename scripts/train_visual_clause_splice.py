"""Fit the registered splice writer once, then emit and score four frozen writing arms.

Run from the repository root with python -m scripts.train_visual_clause_splice.
Only panel.json and panel_images.zip are needed for masked review.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from PIL import Image
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.evaluate_visual_clause_split import Readback, groups_from_png
from scripts.fit_visual_spans import Images
from scripts.natural_reason_data import runs, word
from scripts.read_event_arguments import ink_png
from scripts.train_discourse_twins import single_owner
from scripts.write_visual_clause_splice import DEFAULT, ROOT, source_words, write_page

PUBLIC = ROOT / "references/evidence/clause_splice"
WORK = ROOT / "artifacts/visual_clause_splice_runner"
BAND = ROOT / "models/optical_event_arguments/examples/band_source.png"
PROTOCOL = ROOT / "references/visual_clause_splice_protocol.md"
REGISTERED = "ceb4424b166bdc01dc63ed3f486c2a6fa5eab602be89da13ab21ddeeaf44236d"
BOUNDARY = ROOT / "models/visual_clause_boundary"
BOUNDARY_ROWS = ROOT / "artifacts/visual_clause_split/training/rows.jsonl.gz"
FINITE = ROOT / "models/finite_subject_writer/reader.npz"
CHOOSER = ROOT / "models/reviewed_span_choice/chooser.json.gz"
GRAMMAR = ROOT / "models/visual_span_grammar"
ARMS = ("copy", "no_copy", "ordered", "boundary")
TRAIN, HELD, MASKED = 65536, 256, 32
WIKI = (
    "Source: Wikipedia contributors via WikiSplit, compiled by Jan A. Botha, Manaal Faruqui, "
    "John Alex, Jason Baldridge and Dipanjan Das. https://github.com/google-research-datasets/wiki-split "
    "CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ . "
    "Modifications: native word-image rendering and machine-generated clause revisions."
)
BAND_CREDIT = (
    "Band specimen: Wikipedia contributors via DiscoFuse, Mor Geva, Eric Malmi, "
    "Idan Szpektor and Jonathan Berant. CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/ ."
)


def publish(src, dest):
    """Publish a staged file without replacing a different existing artifact."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        require(sha(src) == sha(dest), f"Conflicting published file {dest}")
    else:
        os.link(src, dest)


def band_case():
    old = ROOT / "references/evidence/finite_subject_writer"
    fit = read(old / "fit.json")
    for name in ("panel.json", "emissions.json"):
        require(
            sha(old / name) == fit["files"][name], "Changed historical band evidence"
        )
    (row,) = (r for r in read(old / "emissions.json") if r["family"] == 33075)
    source = BAND.read_bytes()
    require(sha256(source).hexdigest() == row["source"], "Band source changed")
    ordered = row["arms"]["ordered"]
    (entry,) = (v for v in read(old / "panel.json") if v["id"] == ordered["id"])
    with Image.open(BytesIO(source)) as page:
        words = source_words(page)
    require(tuple(runs(entry["source"])) == words, "Band source transcription differs")
    return words, entry["source"], ordered["image"]


def bindings():
    from scripts.etym import prepare_clause_splice as data
    from ilm.visual_lm import clause_splice as model

    require(sha(PROTOCOL) == REGISTERED, "Changed splice registration")
    settings = ROOT / "references/visual_clause_splice_estimator.md"
    paths = [
        PROTOCOL,
        settings,
        Path(__file__),
        Path(data.__file__),
        Path(model.__file__),
        ROOT / "scripts/write_visual_clause_splice.py",
        PUBLIC / "preparation.json",
        BAND,
    ]
    old = read(ROOT / "references/evidence/finite_subject_writer/fit.json")
    grammar = read(ROOT / "references/evidence/visual_span_grammar/result.json")[
        "model"
    ]
    boundary = read(ROOT / "references/evidence/visual_clause_boundary/fit.json")
    pinned = {
        FINITE: old["weights"],
        CHOOSER: old["chooser"],
        GRAMMAR / "grammar.json": grammar["grammar.json"],
        GRAMMAR / "literals.zip": grammar["literals.zip"],
        BOUNDARY / "boundary.safetensors": boundary["weights"],
        BOUNDARY / "config.json": boundary["model_config"],
        BOUNDARY / "operations.zip": boundary["literal_bank"],
        BOUNDARY_ROWS: boundary["bindings"][str(BOUNDARY_ROWS.relative_to(ROOT))],
    }
    prep = read(PUBLIC / "preparation.json")
    require(prep["protocol_sha256"] == REGISTERED, "Wrong preparation protocol")
    pinned.update(
        {
            Path(data.__file__): prep["code_sha256"],
            PUBLIC / "sources.json": prep["sources_sha256"],
            settings: "c90a3eeaa5eec9eaaf8544d426950e223fde280969b60aa35cace60850534739",
        }
    )
    pinned.update({data.DATA / name: h for name, h in prep["banks_sha256"].items()})
    pinned.update({PUBLIC / name: h for name, h in prep["locators_sha256"].items()})
    pinned.update({ROOT / name: h for name, h in prep["renderer_sha256"].items()})
    for path, expected in pinned.items():
        require(sha(path) == expected, f"Frozen input changed: {path.name}")
    paths.extend(
        ROOT / p
        for p in (
            "ilm/visual_lm/finite_clause_writer.py",
            "ilm/visual_lm/clause_boundary.py",
            "scripts/evaluate_visual_clause_split.py",
            "scripts/read_event_arguments.py",
        )
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in paths} | {
        str(p.relative_to(ROOT)): h for p, h in pinned.items()
    }


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


@contextmanager
def resource_guard(*, fit=False):
    start = monotonic()

    def check(*_):
        if peak_rss() >= 4 << 30:
            raise RuntimeError("Registered 4 GiB RSS ceiling exceeded")
        if fit and monotonic() - start >= 1200:
            raise TimeoutError("Registered twenty-minute fit ceiling exceeded")

    previous = signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, 1, 1)
    try:
        yield
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def capture_fit(data, model_class, bound, band_words):
    """The private checkpoint lets evaluation retry without fitting a second time."""
    checkpoint = WORK / "checkpoint"
    if checkpoint.exists():
        meta = read(checkpoint / "training.json")
        require(
            meta["bindings"] == bound
            and sha(checkpoint / "model.pkl") == meta["weights"],
            "Saved fit binding differs",
        )
        return checkpoint, meta
    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td) / "checkpoint"
        stage.mkdir()
        start = monotonic()
        period = word(".")
        with resource_guard(fit=True):
            model = model_class.fit(data.samples("train"), period=period)
        seconds = monotonic() - start
        require(
            model.n_seen == TRAIN and 0 < model.n_aligned <= TRAIN,
            "Training cohort incomplete",
        )
        # Bind every pre-serialization decision to its case ID. The emitting pass compares
        # the restored plan and both actual outputs to the corresponding native slices.
        plans = {}
        for case, words in data.inputs("test"):
            require(case not in plans, "Repeated held ID")
            plans[case] = list(map(int, model.plan(words)))
        require(len(plans) == HELD, "Incomplete held cohort")
        plans["band/33075"] = list(map(int, model.plan(band_words)))
        band_images = {
            arm: sha256(
                ink_png(render_answer(model.write(band_words, copy=copy)))
            ).hexdigest()
            for arm, copy in (("copy", True), ("no_copy", False))
        }
        model.save(stage / "model.pkl")
        meta = dict(
            bindings=bound,
            training=int(model.n_seen),
            reachable=int(model.n_aligned),
            training_opening=int(model.n_copied),
            period_sha256=sha256(period).hexdigest(),
            period_bytes=len(period),
            fit_seconds=seconds,
            peak_rss_bytes=peak_rss(),
            weights=sha(stage / "model.pkl"),
            model_bytes=(stage / "model.pkl").stat().st_size,
            plans=plans,
            band_images=band_images,
        )
        save(stage / "training.json", meta)
        stage.rename(checkpoint)
    return checkpoint, meta


def native_scores(groups, targets):
    first = bool(groups) and groups[0] == targets[0]
    second = len(groups) >= 2 and groups[1] == targets[1]
    return dict(first=first, second=second, joint=len(groups) == 2 and first and second)


def emit(case, page, source, model, ordered, boundary, frozen_plan, images, archive):
    src_hash = images.add(page)
    raw_page = archive.read(src_hash + ".png")
    with Image.open(BytesIO(raw_page)) as saved_page:
        words = source_words(saved_page)
        require(words == source, f"Source PNG differs at {case}")
        plan = list(map(int, model.plan(words)))
        require(plan == frozen_plan, f"Restored plan differs at {case}")
        cut, resume, start, end = plan
        require(
            0 < cut <= resume < len(words) and 0 <= start <= end <= resume,
            "Invalid learned plan",
        )
        emitted = {}
        for arm, copy in (("copy", True), ("no_copy", False)):
            image = write_page(model, saved_page, copy=copy)
            expected = (
                words[:cut] + (word("."),),
                (words[start:end] if copy else ()) + words[resume:],
            )
            emitted[arm] = image, expected
        ordered_image, _ = ordered.answer(saved_page, ordered=True)
        emitted["ordered"] = ordered_image, None
        boundary_groups, _ = boundary.answer(saved_page)
        emitted["boundary"] = (
            render_answer(boundary_groups),
            tuple(map(tuple, boundary_groups)),
        )
    row = dict(id=case, source=src_hash, plan=plan, arms={})
    outputs = {}
    for arm, (image, expected) in emitted.items():
        image_hash = images.add(image)
        groups = tuple(map(tuple, groups_from_png(archive.read(image_hash + ".png"))))
        if expected is not None:
            require(
                groups == expected,
                f"Actual output differs from native groups at {case}/{arm}",
            )
        outputs[arm] = groups
        row["arms"][arm] = dict(image=image_hash, groups=len(groups), id=None)
    return row, outputs


def panel_entries(panel, row, text, source, outputs):
    decoder = Readback([dict(text=text)])
    (source_text,) = decoder.decode([source], text)
    for arm, groups in outputs.items():
        record = row["arms"][arm]
        key = sha256(
            ("visual-clause-splice/1/" + row["source"] + "/" + record["image"]).encode()
        ).hexdigest()
        record["id"] = key
        item = dict(
            id=key,
            source=dict(text=source_text, png=row["source"] + ".png"),
            answer=dict(
                groups=decoder.decode(groups, text), png=record["image"] + ".png"
            ),
        )
        require(panel.setdefault(key, item) == item, "Opaque panel ID collision")


def release_panel(panel, src, stage):
    names = sorted({r[k]["png"] for r in panel.values() for k in ("source", "answer")})
    with ZipFile(stage / "panel_images.zip", "w") as z:
        z.comment = WIKI.encode()
        for name in names:
            blob = src.read(name)
            require(
                sha256(blob).hexdigest() + ".png" == name,
                "Masked PNG reference mismatch",
            )
            z.writestr(ZipInfo(name), blob)
    save(stage / "panel.json", sorted(panel.values(), key=lambda r: r["id"]))
    for name in ("panel_images.zip", "panel.json"):
        publish(stage / name, PUBLIC / name)
    print(
        f"Masked panel ready: {PUBLIC/'panel.json'} ({len(panel)} distinct source/answer pairs)",
        flush=True,
    )


def boundary_exposure(by_family):
    """The prior cohort's family hash uses case folding and normalized whitespace."""
    hits = []
    seen = supervised = 0
    with gzip.open(BOUNDARY_ROWS) as f:
        for rec in map(json.loads, f):
            seen += 1
            eligible = rec["status"] == "eligible"
            supervised += eligible
            if rec["family"] in by_family:
                hits.append(
                    dict(
                        ids=by_family[rec["family"]],
                        release_row=rec["release_row"],
                        status=rec["status"],
                    )
                )
    require((seen, supervised) == (100000, 51273), "Earlier boundary cohort differs")
    return dict(
        selected=seen,
        supervised=supervised,
        matches=hits,
        scope="Same case-folded, whitespace-normalized source in the prior selected training cohort.",
    )


def evaluate(
    stage, model, data, align, ordered, boundary, checkpoint_meta, band, *, masked
):
    counts = {
        arm: Counter(dict(first=0, second=0, joint=0, single_group=0)) for arm in ARMS
    }
    families, panel, rows, seen = {}, {}, [], set()
    reachable = openings = no_copy_reachable = 0
    paired = {arm: Counter(dict(both=0, gain=0, loss=0, neither=0)) for arm in ARMS[1:]}
    period = word(".")
    with ZipFile(stage / "answers.zip", "w") as archive:
        archive.comment = (WIKI + " " + BAND_CREDIT).encode()
        images = Images(archive)
        labels = iter(data.samples("test"))
        spellings = iter(data.originals("test"))
        for i, (case, source) in enumerate(data.inputs("test")):
            require(case not in seen and case != "band/33075", "Repeated held ID")
            seen.add(case)
            row, outputs = emit(
                case,
                picture(source),
                source,
                model,
                ordered,
                boundary,
                checkpoint_meta["plans"][case],
                images,
                archive,
            )
            # Open this row's references only after all four source-only calls.
            target_id, target_source, targets = next(labels)
            key, text, target_text = next(spellings)
            require(
                key == case == target_id
                and target_source == source
                and tuple(runs(text)) == source,
                f"Source addresses, spelling or pixels differ at {case}",
            )
            family = sha256(" ".join(text.casefold().split()).encode()).hexdigest()
            families.setdefault(family, []).append(case)
            require(
                tuple(tuple(runs(t)) for t in target_text) == targets
                and len(targets) == 2,
                f"Target transcription and native sample differ at {case}",
            )
            action = align(source, targets, period)
            row["reference_plan"] = None if action is None else list(map(int, action))
            row["reachable"] = action is not None
            row["no_copy_reachable"] = action is not None and action[2] == action[3]
            row["opening_words"] = row["plan"][3] - row["plan"][2]
            row["reference_image"] = images.add(render_answer(targets))
            reachable += row["reachable"]
            no_copy_reachable += row["no_copy_reachable"]
            openings += row["opening_words"] > 0
            for arm, groups in outputs.items():
                score = native_scores(groups, targets)
                row["arms"][arm].update(score)
                counts[arm].update(score)
                counts[arm]["single_group"] += len(groups) == 1
            full = row["arms"]["copy"]["joint"]
            for arm in paired:
                other = row["arms"][arm]["joint"]
                outcome = (
                    ("both" if other else "gain")
                    if full
                    else ("loss" if other else "neither")
                )
                paired[arm][outcome] += 1
            if i < masked:
                panel_entries(panel, row, text, source, outputs)
                if i + 1 == masked:
                    release_panel(panel, archive, stage)
            rows.append(row)
        require(
            next(labels, None) is None
            and next(spellings, None) is None
            and len(rows) == HELD
            and len(panel) >= masked
            and seen == set(checkpoint_meta["plans"]) - {"band/33075"},
            "Held roster mismatch",
        )
        words, text, old_hash = band
        with Image.open(BAND) as page:
            band_row, outputs = emit(
                "band/33075",
                page,
                words,
                model,
                ordered,
                boundary,
                checkpoint_meta["plans"]["band/33075"],
                images,
                archive,
            )
        require(
            band_row["source"] == sha(BAND)
            and band_row["arms"]["ordered"]["image"] == old_hash,
            "Band source or historical ordered output drifted",
        )
        decoder = Readback([dict(text=text)])
        band_row["source_text"] = text
        for arm, groups in outputs.items():
            band_row["arms"][arm]["text"] = decoder.decode(groups, text)
        for arm, h in checkpoint_meta["band_images"].items():
            require(
                band_row["arms"][arm]["image"] == h, "Band reply differs after restore"
            )
    save(stage / "emissions.json", rows)
    return dict(
        held=len(rows),
        masked_sources=masked,
        masked_distinct=len(panel),
        reachable=reachable,
        no_copy_reachable=no_copy_reachable,
        opening_used=openings,
        exact=counts,
        paired_joint_vs_copy=paired,
        band=band_row,
        restored_plans=len(rows) + 1,
        restored_native_answers=2 * (len(rows) + 1),
        boundary_exposure=boundary_exposure(families),
    )


def run():
    import torch
    from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
    from ilm.visual_lm.clause_splice import ClauseSpliceWriter, align
    from ilm.visual_lm.finite_clause_writer import FiniteClauseWriter
    from scripts.etym import prepare_clause_splice as data

    torch.set_num_threads(1)
    start = monotonic()
    bound = bindings()
    if (PUBLIC / "fit.json").exists():
        previous = read(PUBLIC / "fit.json")
        require(
            previous["bindings"] == bound
            and sha(DEFAULT) == previous["weights"]
            and all(
                sha(PUBLIC / name) == digest
                for name, digest in previous["files"].items()
            ),
            "Completed release binding differs",
        )
        print(f"Verified existing release {PUBLIC/'fit.json'}")
        return
    band = band_case()
    checkpoint, training = capture_fit(data, ClauseSpliceWriter, bound, band[0])
    with resource_guard(), TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        model = ClauseSpliceWriter.load(checkpoint / "model.pkl")
        ordered = FiniteClauseWriter(FINITE, CHOOSER, GRAMMAR)
        boundary = ClauseBoundaryWriter(BOUNDARY, "learned")
        scores = evaluate(
            stage, model, data, align, ordered, boundary, training, band, masked=MASKED
        )
        names = ("answers.zip", "panel_images.zip", "panel.json", "emissions.json")
        fit = {k: v for k, v in training.items() if k not in ("plans", "band_images")}
        fit["training_reachable"] = fit.pop("reachable")
        fit.update(
            scores,
            files={n: sha(stage / n) for n in names},
            arms=list(ARMS),
            seconds_this_invocation=monotonic() - start,
            peak_rss_bytes=max(training["peak_rss_bytes"], peak_rss()),
            cpu_cores=len(os.sched_getaffinity(0)),
            attribution=dict(wikisplit=WIKI, band=BAND_CREDIT),
            literal="One native full-stop image; both clauses otherwise reuse complete source word images.",
            masked_material=["panel.json", "panel_images.zip"],
            arm_mapping="emissions.json",
        )
        require(
            fit["peak_rss_bytes"] < 4 << 30, "Release exceeded registered RSS ceiling"
        )
        save(stage / "fit.json", fit)
        publish(checkpoint / "model.pkl", DEFAULT)
        for name in (*names, "fit.json"):
            publish(stage / name, PUBLIC / name)
    print(f"Completed {PUBLIC/'fit.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "fit.lock"):
        run()


if __name__ == "__main__":
    main()
