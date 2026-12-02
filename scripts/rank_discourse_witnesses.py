"""Rank the required pictured word against the full finite action distribution."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.discourse_actions import BREAK, STOP, WordImages, batch_for
from ilm.visual_lm.discofuse_writer import DiscourseWriter
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import read_runs
from scripts.evaluate_discourse_twins import load
from scripts.train_discourse_twins import ROOT, WORK, digest, save_json, single_owner

PLAN = ROOT / "references/discofuse_witness_rank_protocol.md"
TOL = 1e-7


def events(groups):
    return [*groups[0], BREAK, *groups[1], STOP]


def free_events(image, trace, index):
    rows = read_runs(image)
    result = []
    for row in rows:
        if row:
            result.extend(index.read_word(word) for word in row)
        else:
            result.append(BREAK)
    if rows == [[]] and trace["steps"] == int(trace["stopped"]):
        result = []
    if trace["stopped"]:
        result.append(STOP)
    if len(result) != trace["steps"]:
        raise ValueError("Raw free pixels and action count disagree")
    return result


def exchange_rows(path, limit):
    selected = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if row["kind"] == "exchange":
                selected.append((i, row))
                if len(selected) == limit:
                    return selected
    raise ValueError("Too few exchange families")


def surface_index(bank_outputs, index, page):
    destinations = [*bank_outputs, *(w for src in page for w in index.variants(src))]
    # Preserve native greedy tie ordering: stop, break, then first reachable surface.
    surface = list(dict.fromkeys(destinations))
    by_word = {w: i for i, w in enumerate(surface, 2)}
    aliases = np.fromiter((by_word[w] for w in destinations), dtype=np.int64)
    return [STOP, BREAK, *surface], aliases, by_word


def choice(bank, pointer, ops, action, surfaces, aliases, lookup, gold, foil, observed=None):
    anchors = torch.cat((bank, pointer)).double()
    probs = (anchors[:, None] + ops.double()).exp().numpy()
    mass = np.bincount(aliases, weights=probs.ravel(), minlength=len(surfaces))
    mass[:2] = action[[2, 1]].double().exp().numpy()
    residual = abs(float(mass.sum()) - 1)
    if residual > 2e-5:
        raise ArithmeticError(f"Next-event mass differs from one by {residual}")
    gold_log, foil_log = (math.log(mass[lookup[w]]) for w in (gold, foil))
    top = int(mass.argmax())
    best_log = math.log(mass[top])
    observed_log = None
    if observed is not None:
        slot = {STOP: 0, BREAK: 1}.get(observed, lookup.get(observed))
        if slot is None or mass[slot] <= 0:
            raise ValueError("A word in the free prefix has no route on the same pictured page")
        observed_log = math.log(mass[slot])
    mass[lookup[gold]] = 0
    rival = int(mass.argmax())
    rival_log = math.log(mass[rival])
    return dict(gold_log=gold_log, foil_log=foil_log, rival_log=rival_log,
                top=surfaces[top], top_log=best_log, rival=surfaces[rival],
                normalization_error=residual, observed_log=observed_log)


@torch.inference_mode()
def measure(model, index, bank_outputs, row, free, archived):
    pages = [row["src"], row["twin_src"]]
    answers = [row["groups"], row["twin_groups"]]
    batch = batch_for(index, [(p, a) for p in pages for a in answers])
    sparse = model.token_logp(batch)
    complete = sparse.sum(1).double().numpy()
    drift = None if archived is None else float(np.max(np.abs(complete - archived)))
    if drift is not None and drift > .02:
        raise ArithmeticError(f"Complete likelihood differs by {drift} nats")
    source = model._source(batch["src"], batch["src_features"])
    bank, pointer, ops, action, _ = model._heads(source, batch["src"], batch["history_features"],
                                                batch["history_ids"])
    scored = {}
    for p, page in enumerate(pages):
        surfaces, aliases, lookup = surface_index(bank_outputs, index, page)
        for h, groups in enumerate(answers):
            words = row["witnesses"][::-1] if h else row["witnesses"]
            pos = [groups[0].index(words[0]), 1 + len(groups[0]) + groups[1].index(words[1])]
            k = 2*p + h
            for c, t in enumerate(pos):
                gold, foil = words[c], words[1-c]
                target = events(groups)
                observed = (free[h][t] if p == h and free[h][:t] == target[:t]
                            and t < len(free[h]) else None)
                score = choice(bank[k, t], pointer[k, t, :len(page)], ops[k, t], action[k, t],
                               surfaces, aliases, lookup, gold, foil, observed)
                difference = abs(score["gold_log"] - float(sparse[k, t]))
                if difference > 2e-4:
                    raise ArithmeticError("Dense outcome and sparse training mass differ")
                scored[p, h, c] = dict(position=t, gold=gold, foil=foil, sparse_error=difference, **score)
    result = []
    for h, groups in enumerate(answers):
        target = events(groups)
        for c in range(2):
            own, other = scored[h, h, c], scored[1-h, h, c]
            t = own["position"]
            gap = own["gold_log"] - own["rival_log"]
            reached = free[h][:t] == target[:t] and len(free[h]) >= t
            actual = free[h][t] if reached and t < len(free[h]) else None
            result.append(dict(**own, history=h, clause=c, full_rank=(
                "win" if gap > TOL else "loss" if gap < -TOL else "tie"),
                other_gold_log=other["gold_log"], other_foil_log=other["foil_log"],
                reversal=(own["gold_log"] > own["foil_log"] and other["foil_log"] > other["gold_log"]),
                reached=reached, free_next=actual, emitted=actual == own["gold"],
                free_top_disagreement=actual is not None and actual != own["top"],
                free_top_gap=None if actual is None else own["top_log"] - own["observed_log"]))
    return dict(id=row["id"], positions=result, max_sequence_error=drift)


def summarize(cases):
    rows = [r for case in cases for r in case["positions"]]
    return dict(families=len(cases), positions=len(rows),
                own_beats_foil=sum(r["gold_log"] > r["foil_log"] for r in rows),
                source_reversal=sum(r["reversal"] for r in rows),
                full_ranking=dict(Counter(r["full_rank"] for r in rows)),
                reversal_but_full_loss=sum(r["reversal"] and r["full_rank"] == "loss" for r in rows),
                four_full_wins=sum(all(r["full_rank"] == "win" for r in case["positions"]) for case in cases),
                free_prefix_reached=sum(r["reached"] for r in rows), reached_and_emitted=sum(r["emitted"] for r in rows),
                free_top_disagreements=sum(r["free_top_disagreement"] for r in rows),
                free_top_disagreements_beyond_tolerance=sum(
                    r["free_top_disagreement"] and r["free_top_gap"] > TOL for r in rows),
                max_unit_mass_error=max(r["normalization_error"] for r in rows),
                max_sparse_log_error=max(r["sparse_error"] for r in rows))


def terminal(work):
    if not all((work / arm / "evaluation/result.json").is_file() for arm in ("ordinary", "paired")):
        raise ValueError("Both completed primary evaluations are required")
    dest = work / "witness-ranking"
    dest.mkdir(exist_ok=True)
    with single_owner(dest / "owner.lock"):
        out = dest / "result.json"
        if out.exists():
            return json.loads(out.read_text())["summary"]
        data = work / "data"
        dev_digest = digest(data / "dev.jsonl")
        if dev_digest != json.loads((data / "manifest.json").read_text())["files"]["dev.jsonl"]:
            raise ValueError("Development roster changed")
        exports = {}
        for arm in ("ordinary", "paired"):
            run = work / arm
            header = json.loads((run / "evaluation/result.json").read_text())
            model = load(run, "cpu")
            raw = run / "evaluation/raw.zip"
            if (header["dev_digest"] != dev_digest or header["arm"] != arm
                    or header["weights"] != digest(run / "model.safetensors")
                    or header["raw"] != digest(raw) or len(header["cases"]) != 1024):
                raise ValueError(f"Invalid terminal evidence for {arm}")
            exports[arm] = (model, header, raw)
        selected = exchange_rows(data / "dev.jsonl", 128)
        results, summaries, inputs = {}, {}, {}
        for arm, (model, header, raw) in exports.items():
            index = WordImages(data)
            bank_outputs = [w for src in index.bank_ids for w in index.variants(src)]
            cases = []
            with ZipFile(raw) as archive:
                for i, row in selected:
                    before = header["cases"][i]
                    if before["id"] != row["id"] or before["kind"] != "exchange":
                        raise ValueError("Terminal row identity mismatch")
                    free = []
                    for h in range(2):
                        blob = archive.read(f"{i:04d}/{h}-answer.png")
                        with Image.open(BytesIO(blob)) as im:
                            free.append(free_events(im, before["free"][h], index))
                    cases.append(measure(model, index, bank_outputs, row, free, before["sequence_logp"]))
            summaries[arm] = summarize(cases)
            # Persist ink hashes for all dynamic surface addresses in this arm.
            used = {r[k] for case in cases for r in case["positions"]
                    for k in ("gold", "foil", "rival", "top", "free_next")
                    if r[k] is not None and r[k] >= 0}
            results[arm] = dict(cases=cases, pixels={w: sha256(index.word_ink(w)).hexdigest() for w in sorted(used)})
            inputs[arm] = dict(weights=header["weights"], raw=header["raw"],
                               evaluation=digest(raw.parent / "result.json"))
        save_json(out, dict(dev=dev_digest, manifest=digest(data / "manifest.json"), inputs=inputs,
                            protocol=digest(PLAN), code=digest(Path(__file__)),
                            summary=summaries, results=results))
        return summaries


@torch.inference_mode()
def preflight(data):
    index = WordImages(data)
    torch.manual_seed(261203)
    model = DiscourseWriter(len(index.bank_ids)).eval()
    bank_outputs = [w for src in index.bank_ids for w in index.variants(src)]
    cases = []
    for _, row in exchange_rows(data / "train.jsonl", 3):
        free = []
        for page, groups_ref in zip((row["src"], row["twin_src"]), (row["groups"], row["twin_groups"]), strict=True):
            groups, trace = model.generate(page, index.features_for(page), index, max_steps=12)
            image = render_answer([[index.word_ink(w) for w in group] for group in groups])
            actions = free_events(image, trace, index)
            if actions != trace["trace"]:
                raise ValueError("Physical action trace disagrees with free pixels")
            # At the empty prefix, native free inference and the separate full-rank
            # calculation must choose precisely the same surface, including controls.
            batch = batch_for(index, [(page, groups_ref)])
            source = model._source(batch["src"], batch["src_features"])
            b, ptr, ops, act, _ = model._heads(source, batch["src"],
                                                batch["history_features"][:, :1],
                                                batch["history_ids"][:, :1])
            surfaces, aliases, lookup = surface_index(bank_outputs, index, page)
            first = choice(b[0, 0], ptr[0, 0], ops[0, 0], act[0, 0], surfaces, aliases,
                           lookup, *row["witnesses"], observed=actions[0])
            if first["top"] != actions[0] or abs(first["top_log"] - trace["logp"][0]) > 2e-5:
                raise ValueError("Full-vocabulary rank disagrees with native decoding")
            free.append(actions)
        cases.append(measure(model, index, bank_outputs, row, free, None))
    summary = summarize(cases)
    print(json.dumps({k: summary[k] for k in (
        "families", "positions", "max_unit_mass_error", "max_sparse_log_error", "free_top_disagreements"
    )}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.preflight:
        preflight(args.work / "data")
    else:
        print(json.dumps(terminal(args.work), indent=2))
