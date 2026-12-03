"""Evaluate the frozen WikiSplit writer on the registered historical ink substitutions."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from ilm.visual_lm.clause_splice import ClauseSpliceWriter, align
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from scripts.etym import prepare_clause_splice as data
from scripts.etym.audit_discourse_coverage import read, require, save, sha
from scripts.evaluate_event_specimens import SPECIMEN_RECORD, SPECIMEN_SHA, paired_counts, registered_tiles
from scripts.evaluate_span_specimens import HEADS, PARQUET, PARQUET_SHA
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.fit_visual_spans import Images
from scripts.natural_reason_data import word
from scripts.read_event_arguments import ink_png
from scripts.train_discourse_twins import single_owner
from scripts.write_visual_clause_splice import DEFAULT, ROOT, source_words, write_page


PRIMARY = ROOT / "references/evidence/clause_splice"
OUT = ROOT / "references/evidence/visual_splice_specimens"
WORK = ROOT / "artifacts/visual_splice_specimens"
PROTOCOL = ROOT / "references/visual_splice_specimens_protocol.md"
PROTOCOL_HASH = "65b7e35dd61bc55a6536be2988d5b472f61d39d671aec43cebe2a82660499eb9"
FIT_HASH = "3f19ab8b0bc990202a66fcc618c99b4d9238d0647fe4e864c0ead53b7c127fda"
ARMS = ("copy", "no_copy")
VIEWS = ("english", "yan", "zhong")
FIELDS = ("cut", "resume", "start", "end")
PNG = "native_pages.zip"


def select_word(words, targets, plan):
    """Apply the eligibility rules in source order, using only reference information."""
    if plan is None:
        return None, "unreachable"
    start, end = plan[2:]
    if start == end:
        return None, "empty_reference_opening"
    for j in range(start, end):
        w = words[j]
        if len(w) >= 3 * 1024 and words.count(w) == 1 and all(clause.count(w) == 1 for clause in targets):
            return j, None
    return None, "no_qualifying_word_in_opening"


def replaced(groups, before, after):
    return tuple(tuple(after if w == before else w for w in group) for group in groups)


def bindings():
    require(sha(PROTOCOL) == PROTOCOL_HASH, "Changed historical splice registration")
    fit_path = PRIMARY / "fit.json"
    require(sha(fit_path) == FIT_HASH, "Changed completed splice fit")
    fit = read(fit_path)
    bound = {PROTOCOL: PROTOCOL_HASH, DEFAULT: fit["weights"], fit_path: FIT_HASH,
             PRIMARY / "emissions.json": fit["files"]["emissions.json"]}
    for path in (data.DATA / "test.sources.zip", data.DATA / "test.targets.zip",
                 PRIMARY / "test.locators.jsonl.gz", PRIMARY / "preparation.json",
                 Path(data.__file__), ROOT / "scripts/write_visual_clause_splice.py",
                 ROOT / "scripts/evaluate_visual_clause_split.py", ROOT / "ilm/visual_lm/clause_splice.py"):
        bound[path] = fit["bindings"][str(path.relative_to(ROOT))]
    for path, expected in bound.items():
        require(sha(path) == expected, f"Changed input {path.name}")
    require(fit["held"] == 256, "Expected the registered 256-source cohort")
    return fit, {str(path.relative_to(ROOT)): value for path, value in bound.items()}


def roster(period):
    selected, exclusions, ids = [], [], set()
    primary = read(PRIMARY / "emissions.json")
    for ordinal, (sample, original, frozen) in enumerate(
        zip(data.samples("test"), data.originals("test"), primary, strict=True), 1
    ):
        sid, words, targets = sample
        require(sid == original[0] == frozen["id"] and sid not in ids, "Wrong release roster")
        ids.add(sid)
        plan = align(words, targets, period)
        require((None if plan is None else list(plan)) == frozen["reference_plan"], "Reference alignment drift")
        require(sha256(ink_png(picture(words))).hexdigest() == frozen["source"], "Source PNG differs")
        require(sha256(ink_png(render_answer(targets))).hexdigest() == frozen["reference_image"],
                "Target PNG differs")
        pos, reason = select_word(words, targets, plan)
        record = dict(id=sid, panel_ordinal=ordinal, reference_plan=plan)
        if reason:
            exclusions.append(dict(**record, reason=reason))
            continue
        spelling = original[1].split()[pos]
        require(word(spelling) == words[pos], "Selected displayed word and release spelling differ")
        record.update(position=pos, word=spelling, cells=len(words[pos]) // 1024,
                      original_word_sha256=sha256(words[pos]).hexdigest())
        selected.append((record, words, targets, frozen))
    require(len(ids) == 256, "Incomplete held cohort")
    return selected, exclusions


def read_output(writer, source, plan, page, arm, images):
    # Score the actual emitted PNG and verify the native production against its addresses.
    image = write_page(writer, page, copy=(arm == "copy"))
    token = images.add(image)
    groups = tuple(map(tuple, groups_from_png(images.archive.read(token + ".png"))))
    cut, resume, start, end = plan
    opening = source[start:end] if arm == "copy" else ()
    require(groups == (source[:cut] + (writer.period,), opening + source[resume:]), "Output/plan mismatch")
    return groups, token


def evaluate(selected, writer, tiles, images):
    cases = []
    for meta, words, targets, frozen in selected:
        pos = meta["position"]
        before = words[pos]
        views, english = {}, {}
        for view, tile in zip(VIEWS, (before, *tiles), strict=True):
            source = words[:pos] + (tile,) + words[pos + 1:]
            target = replaced(targets, before, tile)
            page = picture(source)
            decoded = source_words(page)
            require(decoded == source, "Changed word images at the source interface")
            plan = list(writer.plan(decoded))
            result = dict(source=images.add(page), reference=images.add(render_answer(target)),
                          source_occurrences=source.count(tile), plan=plan, arms={})
            if view == "english":
                require(plan == frozen["plan"] and result["source"] == frozen["source"],
                        "Original source or free plan differs from the primary run")
            for arm in ARMS:
                groups, token = read_output(writer, source, plan, page, arm, images)
                counts = [g.count(tile) for g in groups]
                exact = [g == t for g, t in zip(groups, target, strict=True)]
                if view == "english":
                    require(token == frozen["arms"][arm]["image"], "Original emitted PNG did not replay")
                    english[arm] = groups
                result["arms"][arm] = dict(
                    output=token, occurrences=counts, once_in_each=(counts == [1, 1]),
                    exact_clauses=exact, exact_reference=all(exact),
                    equals_substituted_english=(groups == replaced(english[arm], before, tile)),
                )
            views[view] = result
        cases.append(dict(**meta, views=views))
    return cases


def summarize(cases):
    summary = {}
    comparisons = {}
    for arm in ARMS:
        rows = [{v: c["views"][v]["arms"][arm] for v in VIEWS} for c in cases]
        original = [row["english"]["once_in_each"] for row in rows]
        both = [all(row[v]["once_in_each"] for v in VIEWS[1:]) for row in rows]
        comparisons[arm] = both
        summary[arm] = dict(
            by_view={
                v: {field: sum(row[v][field] for row in rows)
                    for field in ("once_in_each", "exact_reference", "equals_substituted_english")}
                for v in VIEWS
            },
            both_substitutions={field: sum(all(row[v][field] for v in VIEWS[1:]) for row in rows)
                                for field in ("once_in_each", "exact_reference", "equals_substituted_english")},
            english_vs_both=paired_counts(original, both, "english", "historical"),
        )
    stability = {}
    for view in VIEWS[1:]:
        pairs = [(c["views"]["english"]["plan"], c["views"][view]["plan"]) for c in cases]
        stability[view] = dict(all_four=sum(a == b for a, b in pairs),
                               **{f: sum(a[i] == b[i] for a, b in pairs) for i, f in enumerate(FIELDS)})
    stability["both_all_four"] = sum(all(c["views"][v]["plan"] == c["views"]["english"]["plan"]
                                         for v in VIEWS[1:]) for c in cases)
    summary["plan_stability"] = stability
    summary["paired_both_substitutions"] = paired_counts(*[comparisons[a] for a in ARMS], "copy", "no_copy")
    return summary


def examples(cases, stage):
    first = dict(success=None, failure=None, loss_from_english=None, gain_from_english=None)
    for case in cases:
        views = case["views"]
        miss = [v for v in VIEWS[1:] if not views[v]["arms"]["copy"]["once_in_each"]]
        english = views["english"]["arms"]["copy"]["once_in_each"]
        labels = ["failure" if miss else "success"]
        if english and miss:
            labels.append("loss_from_english")
        if not english and not miss:
            labels.append("gain_from_english")
        for key in labels:
            if first[key] is None:
                first[key] = dict(id=case["id"], panel_ordinal=case["panel_ordinal"], view=miss[0] if miss else "yan")
    # Export convenient lossless links to the first examples. Every view is also in the archive.
    by_id = {c["id"]: c for c in cases}
    with ZipFile(stage / PNG) as archive:
        for key, example in first.items():
            if example is None:
                continue
            view = by_id[example["id"]]["views"][example["view"]]
            directory = stage / key
            directory.mkdir()
            for name, token in (("source", view["source"]), ("copy", view["arms"]["copy"]["output"]),
                                ("no_copy", view["arms"]["no_copy"]["output"])):
                (directory / (name + ".png")).write_bytes(archive.read(token + ".png"))
    return first


def run():
    start = monotonic()
    fit, bound = bindings()
    selected, exclusions = roster(word("."))
    writer = ClauseSpliceWriter.load(DEFAULT)
    require(sha(DEFAULT) == fit["weights"] and sha256(writer.period).hexdigest() == fit["period_sha256"],
            "Wrong restored writer")
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "evaluation.lock"), TemporaryDirectory(dir=OUT.parent) as td:
        if OUT.exists():
            raise FileExistsError(OUT)
        stage = Path(td) / "publication"
        stage.mkdir()
        with ZipFile(stage / PNG, "x") as archive:
            archive.comment = (fit["attribution"]["wikisplit"] + " Historical substitutions: Guan et al., "
                               "EVOBC, CC BY-NC-SA 4.0; 64-to-32 pixel BOX resampling.").encode()
            images = Images(archive)
            tiles, provenance = registered_tiles(images)
            require(tuple(s["char"] for s in provenance) == tuple(HEADS) == ("言", "中"), "Wrong specimen order")
            require(all(len(t) == 1024 and sha256(t).hexdigest() == s["historical_ink_sha256"]
                        for t, s in zip(tiles, provenance, strict=True)), "Wrong native specimen")
            cases = evaluate(selected, writer, tiles, images)
        with ZipFile(stage / PNG) as archive:
            names = archive.namelist()
            require(len(names) == len(images.saved) and
                    all(name == sha256(archive.read(name)).hexdigest() + ".png" for name in names),
                    "Archived PNG digest mismatch")
        summary = summarize(cases)
        first = examples(cases, stage)
        result = dict(
            protocol_commit="a58047ef", input_sha256=bound, specimens=provenance,
            source_specimen_record=str(SPECIMEN_RECORD.relative_to(ROOT)),
            source_specimen_record_sha256=SPECIMEN_SHA, parquet=str(PARQUET.relative_to(ROOT)),
            parquet_sha256=PARQUET_SHA, credit=archive.comment.decode(), archive=PNG,
            archive_sha256=sha(stage / PNG), archive_distinct_pngs=len(images.saved),
            code_sha256={p: sha(ROOT / p) for p in (
                "scripts/eval_visual_splice_specimens.py", "scripts/evaluate_event_specimens.py",
                "scripts/evaluate_span_specimens.py", "scripts/fit_visual_spans.py",
                "ilm/visual_lm/clause_splice.py", "ilm/visual_lm/event_arguments.py",
                "ilm/visual_lm/subject_route.py", "ilm/visual_lm/natural_reason.py",
                "ilm/visual_lm/grounded_ink.py", "scripts/read_event_arguments.py",
            )},
            cpu_affinity=sorted(os.sched_getaffinity(0)), seconds=monotonic() - start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            examined=len(cases) + len(exclusions), selected=len(cases),
            exclusions=exclusions, exclusion_counts=dict(Counter(row["reason"] for row in exclusions)),
            view_order=VIEWS, plan_order=FIELDS, first_examples=first, summary=summary, cases=cases,
        )
        save(stage / "result.json", result)
        stage.rename(OUT)
    print(result["examined"], result["selected"], result["exclusion_counts"], summary, first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    run()
