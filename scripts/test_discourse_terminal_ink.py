"""Measure how the final visible punctuation boundary affects the released paired writer."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from PIL import Image
from ilm.visual_lm.discourse_actions import BREAK, SIZE, WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from scripts.evaluate_discourse_twins import load
from scripts.natural_reason_data import glyph
from scripts.release_discourse_twins import pixel_id
from scripts.score_discourse_transfer import file_hash, require
from scripts.train_discourse_twins import ROOT, save_json, single_owner
from scripts.transfer_discourse_twins import inputs

MODELS = ROOT / "models/discofuse_visual_twins/paired"
HELD = ROOT / "references/evidence/discofuse_paired_writer/terminal"
TRANSFER = ROOT / "artifacts/discofuse_paired_writer/dictionary-transfer"
WORK = ROOT / "artifacts/discourse_terminal_ink"
VERSIONS = ("native", "closed", "detached", "attached")
CELL_BYTES = SIZE**2


def encoded(image):
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def runs(data):
    with Image.open(BytesIO(data)) as image:
        return tuple(word for line in read_runs(image) for word in line)


def endings(words, marks):
    """Change only the grouping of the terminal mark, supplying a period if absent."""
    period, question, exclamation = marks
    final = words[-1]
    terminal = final[-CELL_BYTES:]
    if terminal in (period, question, exclamation):
        closed = words
    else:
        terminal = period
        closed = (*words[:-1], final + terminal)
    last = closed[-1]
    if len(last) > CELL_BYTES:
        detached = (*closed[:-1], last[:-CELL_BYTES], terminal)
    else:
        detached = closed
    if len(detached) > 1:
        attached = (*detached[:-2], detached[-2] + terminal)
    else:
        attached = detached
    expected = b"".join(words) + (period if closed != words else b"")
    require(
        all(b"".join(v) == expected for v in (closed, detached, attached)),
        "Changed body ink",
    )
    return dict(native=words, closed=closed, detached=detached, attached=attached)


def cohort():
    require(
        file_hash(HELD / "release.json")
        == "df54bfa862892060400764aed0f3ecf84e1cfa7a7562f47974a1b92bd3b9ca03",
        "Changed Wikipedia release",
    )
    release = json.loads((HELD / "release.json").read_bytes())
    require(
        file_hash(HELD / "held-index.json") == release["index_sha256"],
        "Changed image index",
    )
    require(
        file_hash(HELD / "held-images.zip") == release["archive_sha256"],
        "Changed image archive",
    )
    require(
        file_hash(HELD / "paired.json") == release["arms"]["paired"]["result"],
        "Changed scores",
    )
    entries = json.loads((HELD / "held-index.json").read_bytes())[:32]
    grades = json.loads((HELD / "paired.json").read_bytes())["cases"][:32]
    cases = {}
    with ZipFile(HELD / "held-images.zip") as z:
        for entry, grade in zip(entries, grades, strict=True):
            require(entry["id"] == grade["id"], "Changed Wikipedia order")
            images = entry["versions"][0]
            cases[f"wiki/{entry['id']}"] = (
                z.read(images["source"]),
                z.read(images["paired"]),
                grade["free"][0],
                z.read(images["target"]),
            )

    path = TRANSFER / "scoring/result.json"
    require(
        file_hash(path)
        == "6732ca83b46e2999bba4191620848ab86b2c8f5f900df79020b8db6fea9d9893",
        "Changed dictionary scores",
    )
    score = json.loads(path.read_bytes())
    require(
        file_hash(TRANSFER / "answers.zip") == score["packet_sha256"]["answers.zip"],
        "Changed dictionary outputs",
    )
    require(
        file_hash(TRANSFER / "emissions.json")
        == score["packet_sha256"]["emissions.json"],
        "Changed dictionary emission traces",
    )
    ledger = json.loads((TRANSFER / "emissions.json").read_bytes())["ledger"]
    traces = {r["case"]: r["trace"] for r in ledger if r["arm"] == "paired"}
    with ZipFile(TRANSFER / "answers.zip") as z:
        for case, _, _, selected in inputs():
            trace = traces[case]
            cases[case] = (selected, z.read(f"{case}/paired.png"), trace, None)
    require(len(cases) == 80, "Incomplete control or transfer cohort")
    return cases


def summarize(rows):
    panels = {}
    for panel in ("wiki", "dictionary"):
        records = [r for r in rows if r["panel"] == panel]
        measures = ["stopped", "any_break", "two_groups_and_stop"]
        if panel == "wiki":
            measures.append("exact")
        metrics = {}
        for version in VERSIONS:
            group = [r["versions"][version] for r in records]
            metrics[version] = dict(
                pages=len(group),
                changed=sum(v["changed"] for v in group),
                **{key: sum(v[key] for v in group) for key in measures},
            )
        transitions = {}
        for first, second in (
            ("native", "closed"),
            ("native", "attached"),
            ("native", "detached"),
            ("attached", "detached"),
        ):
            transitions[f"{first}_to_{second}"] = {}
            for key in measures:
                moves = Counter(
                    (r["versions"][first][key], r["versions"][second][key])
                    for r in records
                )
                transitions[f"{first}_to_{second}"][key] = dict(
                    gains=moves[False, True],
                    losses=moves[True, False],
                    both=moves[True, True],
                    neither=moves[False, False],
                )
        panels[panel] = dict(counts=metrics, transitions=transitions)
    return panels


def run(stage):
    torch.set_num_threads(1)
    require(len(os.sched_getaffinity(0)) == 1, "Launch on one assigned CPU core")
    model = load(MODELS, "cpu")
    index = WordImages.from_motors(MODELS / "motors.zip")
    marks = tuple(glyph(c) for c in ".?!")
    require(
        marks[0] == index.tiles[index.edits.period].tobytes(), "Wrong native period"
    )
    cases = cohort()
    rows = {}
    traces = {}
    cache = {}
    started = monotonic()
    with ZipFile(stage / "pixels.zip", "w", compression=ZIP_DEFLATED) as archive:
        for (
            version
        ) in VERSIONS:  # Verify every native case before running an intervention.
            for case, (original, old, baseline, reference) in cases.items():
                native = runs(original)
                words = endings(native, marks)[version]
                page = original if words == native else encoded(picture(words))
                page_hash = sha256(page).hexdigest()
                require(runs(page) == words, f"Input layout lost ink at {case}")
                if (case, page_hash) not in cache:
                    ids = [index.read_word(w) for w in runs(page)]
                    groups, trace = model.generate(
                        ids, index.features_for(ids), index, max_steps=100
                    )
                    answer = encoded(
                        render_answer([[index.word_ink(w) for w in g] for g in groups])
                    )
                    counts = dict(
                        stopped=trace["stopped"],
                        steps=trace["steps"],
                        any_break=BREAK in trace["trace"],
                        breaks=trace["trace"].count(BREAK),
                        two_groups_and_stop=trace["stopped"]
                        and len(groups) == 2
                        and all(bool(g) for g in groups),
                    )
                    if reference is not None:
                        counts["exact"] = trace["stopped"] and pixel_id(
                            answer
                        ) == pixel_id(reference)
                    cache[case, page_hash] = (
                        sha256(answer).hexdigest(),
                        counts,
                        version,
                    )
                    archive.writestr(f"{case}/{version}-source.png", page)
                    archive.writestr(f"{case}/{version}-answer.png", answer)
                    traces[f"{case}/{version}"] = trace
                    if version == "native":
                        require(
                            pixel_id(answer) == pixel_id(old),
                            f"Native output pixels differ at {case}",
                        )
                        for key in ("stopped", "steps", "two_groups_and_stop", "exact"):
                            if key in baseline:
                                require(
                                    counts[key] == baseline[key],
                                    f"Native {key} differs at {case}",
                                )
                        if "trace" in baseline:
                            require(
                                [j for j, a in enumerate(trace["trace"]) if a == BREAK]
                                == [
                                    j
                                    for j, a in enumerate(baseline["trace"])
                                    if a == BREAK
                                ],
                                "Native BREAK mismatch",
                            )
                answer_hash, counts, saved = cache[case, page_hash]
                row = rows.setdefault(
                    case,
                    dict(
                        case=case,
                        panel="wiki" if reference is not None else "dictionary",
                        versions={},
                    ),
                )
                row["versions"][version] = dict(
                    source_sha256=page_hash,
                    answer_sha256=answer_hash,
                    stored_as=saved,
                    changed=(words != native),
                    **counts,
                )
                require(
                    monotonic() - started < 1800
                    and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    < 4 * 1024**2,
                    "Resource ceiling exceeded",
                )
    panels = summarize(rows.values())
    qualifies = {}
    for v in VERSIONS[1:]:
        d = panels["dictionary"]["counts"]
        lost = panels["wiki"]["transitions"][f"native_to_{v}"]["exact"]["losses"]
        qualifies[v] = (
            d[v]["two_groups_and_stop"] - d["native"]["two_groups_and_stop"] >= 12
            and lost <= 3
        )
    save_json(stage / "traces.json", traces)
    return dict(
        panels=panels,
        qualifies_for_fresh_review=qualifies,
        cases=list(rows.values()),
        weights_sha256=file_hash(MODELS / "model.safetensors"),
        motors_sha256=file_hash(MODELS / "motors.zip"),
        fitted=False,
        unique_decodes=len(cache),
        seconds=monotonic() - started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        pixels_sha256=file_hash(stage / "pixels.zip"),
        traces_sha256=file_hash(stage / "traces.json"),
    )


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "owner.lock"), TemporaryDirectory(dir=WORK) as temp:
        if (WORK / "result.json").exists():
            raise SystemExit("Terminal measurement already exists")
        stage = Path(temp)
        result = run(stage)
        for name in ("pixels.zip", "traces.json"):
            (stage / name).replace(WORK / name)
        save_json(WORK / "result.json", result)
        print(
            json.dumps(
                dict(
                    panels=result["panels"],
                    qualifies=result["qualifies_for_fresh_review"],
                ),
                indent=2,
            )
        )
