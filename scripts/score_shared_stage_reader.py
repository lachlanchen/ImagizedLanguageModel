"""Test fresh pictured instructions and recount the unchanged writer's stopped ink."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from zipfile import ZipFile
import numpy as np

from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.audit_history_routes import ink_reference
from scripts.author_shared_stage_requests import OUT
from scripts.author_pictured_modifiers import OUT as PREV, WORK as PREV_WORK
from scripts.score_pictured_modifiers import group, add
from scripts.evaluate_page_inventory import asked
from scripts.train_page_inventory import (
    MODEL as WRITER,
    OUT as INVENTORY,
    KEYS,
    TYPES,
    pixels,
    sha,
    write_json,
)
from scripts.train_pictured_modifiers import MODEL
from scripts.train_sourced_history import STAGES
from scripts.train_shared_stage_reader import DEST
from scripts.write_lexical_clause import read_page


def read(path):
    return json.loads(path.read_text())


def check_symmetry(reader, questions):
    seqs = [reader.segment(ink_ids(pixels(q))) for q in questions]

    def scores(sequences):
        return reader.logits(reader.views(sequences), reader.coef, reader.bias)

    original = scores(seqs)
    errors = []
    for perm in permutations(range(3)):
        permuted = [
            tuple(v if v >= 0 else reader.markers[perm[-v - 1]] for v in s)
            for s in seqs
        ]
        order = [
            i if i % 6 < 3 else (i // 6) * 6 + 3 + perm[i % 6 - 3] for i in range(12)
        ]
        errors.append(float(np.max(np.abs(scores(permuted)[:, order] - original))))
    assert max(errors) < 1e-9, errors
    return dict(
        questions=len(seqs), permutations=6, maximum_abs_logit_error=max(errors)
    )


def main():
    result = OUT / "result.json"
    if result.exists():
        raise FileExistsError(result)
    panel = read(OUT / "panel.json")
    old_pairs = read(PREV / "qualified_questions.json")["pairs"]
    old_questions = read(INVENTORY / "second_author.json")["questions"]
    bank = read(PREV / "result.json")
    ledger = read(PREV / "pages.json")
    assert bank["page_receipt"] == sha(PREV / "pages.json")
    corpus = PREV_WORK / "emissions.zip"
    assert sha(corpus) == bank["physical_archive"]
    old_routes = read(PREV / "routes.json")
    pairs = [
        (name, p)
        for name, entries in [("fresh", panel["pairs"]), ("previous", old_pairs)]
        for p in entries
    ]
    singles = panel["histories"]
    questions = sorted(
        set(old_routes)
        | {q for _, p in pairs for _, q in p["members"]}
        | {x["question"] for x in singles}
    )
    models = dict(
        fragment=PicturedCues(WRITER / "pictured_cues.npz"),
        ordered=ModifierReader.load(MODEL / "ordered.npz"),
    )
    fit = read(OUT / "fit.json")
    for name, arm in fit["arms"].items():
        path = DEST / (name + ".npz")
        assert sha(path) == arm["sha256"]
        models[name] = ModifierReader.load(path)
    shared = models["shared-stage"]
    symmetry = check_symmetry(shared, questions)
    predictions = {}
    recognized = {}
    for q in questions:
        cells = pixels(q)
        predictions[q] = {name: model.locate(cells) for name, model in models.items()}
        for name in ("fragment", "ordered"):
            if q in old_routes:
                assert predictions[q][name][0] == old_routes[q][name][0]
        recognized[q] = [(-v - 1) for v in shared.segment(ink_ids(cells)) if v < 0]
    routing, per_frame, physical, retained = (defaultdict(Counter) for _ in range(4))
    full_groups = defaultdict(list)
    examples = {}
    for name, p in pairs:
        a, b = [group(p["lang"], k) for k, q in p["members"]]
        x, y = [q for k, q in p["members"]]
        for model in models:
            both = predictions[x][model][0] == a and predictions[y][model][0] == b
            add(routing, f"{name}/{model}/{p['lang']}/{p['kind']}", both)
            if name == "fresh":
                add(per_frame, f"{model}/{p['lang']}/{p['frame']}", both)
    for s in singles:
        lang, q = s["lang"], s["question"]
        for name in models:
            add(
                routing,
                f"fresh/{name}/{lang}/full",
                predictions[q][name][0] == group(lang, "full"),
            )
    key_indices = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    comparisons = 0
    with ZipFile(corpus) as z:

        @lru_cache(512)
        def ink(member):
            if not member:
                return b""
            data = z.read(member)
            assert sha256(data).hexdigest() + ".png" == member
            return read_strip(BytesIO(data)).tobytes()

        for idx, r in enumerate(ledger):
            _, labels, vals = read_page(BytesIO(z.read(r["page"])))
            fields = {
                key_indices[k.tobytes()]: v.tobytes()
                for k, v in zip(labels, vals, strict=True)
            }
            targets = [ink_reference(fields, l, k) for l in ("en", "zh") for k in TYPES]
            emissions = [ink(path) for path in r["emitted"]]

            def correct(q, model, g):
                nonlocal comparisons
                comparisons += 1
                i = predictions[q][model][0]
                return r["stopped"][i] and emissions[i] == targets[g]

            if r["cohort"] == "fresh":
                for name, p in pairs:
                    l = p["lang"]
                    (ka, x), (kb, y) = p["members"]
                    a, b = group(l, ka), group(l, kb)
                    if targets[a] == targets[b]:
                        continue
                    outcome = {}
                    for model in models:
                        # Both comparisons are counted even when the first member fails.
                        hits = (correct(x, model, a), correct(y, model, b))
                        outcome[model] = all(hits)
                        add(physical, f"{name}/{model}/{l}/{p['kind']}", all(hits))
                    if name == "fresh" and r["version"] == "original":
                        improved = (
                            outcome["shared-stage"] and not outcome["canonical-stage"]
                        )
                        missed = not outcome["shared-stage"]
                        for label, eligible in (
                            ("gain", improved),
                            ("miss", missed),
                            ("pass", not missed),
                        ):
                            if not eligible:
                                continue
                            key = l + "-" + label
                            if key not in examples:
                                ix = [predictions[q]["shared-stage"][0] for q in (x, y)]
                                examples[key] = dict(
                                    row=idx,
                                    entry=r["entry"],
                                    head=r["head"],
                                    frame=p["frame"],
                                    requests=[x, y],
                                    page=r["page"],
                                    expected=[a, b],
                                    selected=ix,
                                    stopped=[r["stopped"][i] for i in ix],
                                    answers=[r["emitted"][i] for i in ix],
                                    both_exact=outcome,
                                )
                for s in singles:
                    for model in models:
                        add(
                            physical,
                            f"fresh/{model}/{s['lang']}/full",
                            correct(s["question"], model, group(s["lang"], "full")),
                        )
            else:
                for l, k, slot, q in asked(old_questions, r["version"], None):
                    for model in models:
                        key = f"{model}/{l}/"
                        yes = correct(q, model, group(l, k))
                        if k in STAGES:
                            add(
                                retained,
                                key
                                + (
                                    "present" if STAGES.index(k) in fields else "absent"
                                ),
                                yes,
                            )
                        if r["version"] == "original":
                            add(retained, key + k + "/original", yes)
                        if k == "full":
                            full_groups[key, r["family"], slot].append(yes)
        for (key, _, _), items in full_groups.items():
            if len(items) > 1:
                assert len(items) == 6
                add(retained, key + "full/six", all(items))
        for key, e in examples.items():
            dest = DEST / "examples" / key
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "page.png").write_bytes(z.read(e["page"]))
            for i, (q, path) in enumerate(
                zip(e["requests"], e["answers"], strict=True), 1
            ):
                strip(pixels(q)).save(dest / f"question{i}.png")
                if path:
                    (dest / f"answer{i}.png").write_bytes(z.read(path))
            write_json(dest / "reading.json", e)
    for key, counts in retained.items():
        if key.split("/")[0] in ("fragment", "ordered"):
            assert counts == bank["retention"][key]
    for key, counts in physical.items():
        panel_name, model, l, k = key.split("/")
        if panel_name == "previous" and model in ("ordered", "fragment"):
            assert counts == bank["pairs"][f"{model}/{l}/{k}/distinct"]
    write_json(
        OUT / "predictions.json", dict(scores=predictions, stage_mentions=recognized)
    )
    write_json(
        result,
        dict(
            routing=routing,
            frames=per_frame,
            physical=physical,
            retention=retained,
            examples=examples,
            symmetry=symmetry,
            comparisons=comparisons,
            page_versions=len(ledger),
            fit=sha(OUT / "fit.json"),
            questions=sha(OUT / "panel.json"),
            predictions=sha(OUT / "predictions.json"),
            prior_archive=sha(corpus),
        ),
    )


if __name__ == "__main__":
    main()
