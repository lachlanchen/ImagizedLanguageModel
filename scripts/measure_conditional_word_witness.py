"""Replay the registered same-history word choices of the frozen optical writers.

Run from the repository root with python -m scripts.measure_conditional_word_witness.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.grounded_ink import BEGIN, BREAK, load_writer, render_answer
from ilm.visual_lm.natural_reason import read_runs, shape
from scripts.fit_grounded_ink_writer import load_training
from scripts.measure_paired_word_binding import MODEL, PUBLIC, ROOT, images_for, make_pair

PROTOCOL = ROOT / "references/conditional_word_witness_protocol.md"
OUT = PUBLIC.parent / "conditional_word_witness"
ARMS = ("ordinary", "witnessed")
STOP = 0
TOL = 1e-7


def fingerprint(data):
    return sha256(data).hexdigest()


def stream(groups, stopped=True):
    events = []
    for i, words in enumerate(groups):
        if i:
            events.append(BREAK)
        events.extend(words)
    if stopped:
        events.append(STOP)
    return events


def pixels(blob):
    with Image.open(BytesIO(blob)) as image:
        return image.convert("L")


def require_same_image(left, right):
    if not np.array_equal(np.asarray(left), np.asarray(right)):
        raise ValueError("Native replay differs from archived pixels")


def read_free(blob, trace):
    if fingerprint(blob) != trace["answer_sha256"]:
        raise ValueError("Archived free-output digest mismatch")
    image = pixels(blob)
    words = sum(read_runs(image), [])
    groups, offset = [], 0
    for count in trace["words"]:
        groups.append(words[offset:offset + count])
        offset += count
    require_same_image(render_answer(groups), image)
    events = stream(groups, trace["stop"])
    if offset != len(words) or len(events) != trace["steps"]:
        raise ValueError("Archived pixels, layout and action trace do not agree")
    return events


def features(events):
    return torch.from_numpy(np.stack([shape(w if isinstance(w, bytes) else b"")
                                      for w in events]))[None]


def label(action):
    if action == STOP:
        return "stop"
    if action == BREAK:
        return "break"
    return fingerprint(action)


def conditional(net, source, groups, expected):
    """Compute complete gold/foil masses and distinct-rival lower bounds."""
    target = stream(groups)
    src = source["src"]
    address = dict(net.address)
    for word in [*src, *(w for g in groups for w in g)]:
        if word not in address:
            address[word] = len(address) + 1
    index = [STOP] + list(address)
    source_ids = torch.tensor([[address[w] for w in src]])
    encoded = net.encode(features(src), torch.tensor([source["regions"]]))
    history = [BEGIN, *target[:-1]]
    history_ids = torch.tensor([[address[w] if isinstance(w, bytes) else w for w in history]])
    bank, pointer, routes, _, context, _ = net.heads(
        encoded, features(history), history_ids, source_ids
    )
    mass = torch.nn.functional.pad(bank[0].double().exp(), (0, len(index) - bank.shape[-1]))
    mass.scatter_add_(1, source_ids.expand(len(target), -1), pointer[0].double().exp())
    gold_pos = [groups[0].index(expected[0]), len(groups[0]) + 1 + groups[1].index(expected[1])]
    keys = [(t, w) for t, w in enumerate(target) if isinstance(w, bytes)]
    keys.extend((t, expected[1 - clause]) for clause, t in enumerate(gold_pos))
    reachable = [(t, w) for t, w in keys if min(net.glyph_ids(w)) > 0]
    spell = {}
    if reachable:
        times = [t for t, w in reachable]
        logps = net.spelling(context[0, times], [net.glyph_ids(w) for t, w in reachable])
        spell = dict(zip(reachable, (logps.double() + routes[0, times, 1].double()).tolist(), strict=True))

    def log_mass(t, word):
        if word == BREAK:
            return float(routes[0, t, 2])
        if word == STOP:
            return float(bank[0, t, STOP])
        direct = float(mass[t, address[word]])
        return float(np.logaddexp(math.log(direct) if direct else -math.inf,
                                  spell.get((t, word), -math.inf)))

    points = []
    for clause, t in enumerate(gold_pos):
        gold, foil = expected[clause], expected[1 - clause]
        direct = mass[t].clone()
        direct[address[gold]] = 0
        p, i = direct.max(0)
        lower = math.log(float(p))
        rival = index[int(i)]
        if float(routes[0, t, 2]) > lower:
            rival, lower = BREAK, float(routes[0, t, 2])
        gold_log, foil_log = log_mass(t, gold), log_mass(t, foil)
        points.append(dict(position=t, gold=label(gold), foil=label(foil),
                           gold_log=gold_log, foil_log=foil_log,
                           rival=label(rival), rival_lower_log=lower))
    return math.fsum(log_mass(t, w) for t, w in enumerate(target)), points


def summarize(rows):
    def counts(group):
        return dict(positions=len(group),
                    own_prefers_gold=sum(r["gold_log"] > r["foil_log"] for r in group),
                    strict_reversals=sum(r["source_reversal"] for r in group),
                    outranked=sum(r["outranked"] for r in group),
                    unresolved=sum(not r["outranked"] for r in group),
                    reached=sum(r["reached"] for r in group),
                    reached_and_emitted=sum(r["emitted"] for r in group))
    families = Counter(r["family"] for r in rows if r["source_reversal"])
    beaten = Counter(r["family"] for r in rows if r["outranked"])
    return dict(total=counts(rows),
                by_clause=[counts([r for r in rows if r["clause"] == i]) for i in range(2)],
                by_history=[counts([r for r in rows if r["history"] == i]) for i in range(2)],
                families_all_four_reverse=sum(n == 4 for n in families.values()),
                families_all_four_outranked=sum(n == 4 for n in beaten.values()),
                families_any_outranked=len(beaten))


@torch.inference_mode()
def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    saved = json.loads((PUBLIC / "result.json").read_bytes())
    archive_path = PUBLIC / "outputs.zip"
    if fingerprint(archive_path.read_bytes()) != saved["raw_archive_sha256"]:
        raise ValueError("Unexpected optical archive")
    for name, digest in saved["inputs"].items():
        if fingerprint((ROOT / name).read_bytes()) != digest:
            raise ValueError(f"Changed registered input: {name}")
    cases = {r["id"]: r for r in load_training() if r["id"].startswith("dictionary/")}
    if set(cases) != {r["id"] for r in saved["pages"]}:
        raise ValueError("Dictionary roster changed")
    models = {arm: load_writer(arm) for arm in ARMS}
    rows = {arm: [] for arm in models}
    replays, images = [], {}
    with ZipFile(archive_path) as archive:
        def get(name):
            blob = archive.read(name)
            images[name] = fingerprint(blob)
            return blob

        for case in saved["pages"]:
            name = case["id"]
            pair = make_pair(cases[name])
            if case["eligible"] != (pair is not None):
                raise ValueError(f"Eligibility changed: {name}")
            if pair is None:
                continue
            pages, words = pair
            if list(map(fingerprint, words)) != case["witnesses"]:
                raise ValueError(f"Witness mismatch: {name}")
            for side, page in enumerate(pages):
                native_page, _ = images_for(page)
                require_same_image(native_page, pixels(get(f"{name}/{side}-page.png")))
                require_same_image(render_answer(page["groups"]), pixels(get(f"{name}/{side}-target.png")))
            for arm, model in models.items():
                for h, page in enumerate(pages):
                    expected = words[::-1] if h else words
                    target = stream(page["groups"])
                    free = read_free(get(f"{name}/{arm}/{h}-answer.png"), case[arm]["outputs"][h])
                    scored = []
                    for side, source in enumerate(pages):
                        logp, points = conditional(model, source, page["groups"], expected)
                        original = case[arm]["log_probabilities"][side][h]
                        if abs(logp - original) > .002:
                            raise ArithmeticError(f"Complete likelihood mismatch: {name}, {arm}, {h}, {side}")
                        replays.append(dict(family=name, arm=arm, page=side, history=h,
                                            previous=original, reconstructed=logp))
                        scored.append(points)
                    for c, (own, other) in enumerate(zip(scored[h], scored[1-h], strict=True)):
                        t = own["position"]
                        reached = free[:t] == target[:t] and len(free) >= t
                        rows[arm].append(dict(
                            family=name, history=h, clause=c, **own,
                            other_gold_log=other["gold_log"], other_foil_log=other["foil_log"],
                            source_reversal=own["gold_log"] > own["foil_log"] and
                                            other["foil_log"] > other["gold_log"],
                            outranked=max(own["rival_lower_log"], own["foil_log"]) - own["gold_log"] > TOL,
                            reached=reached, emitted=reached and free[t:t+1] == [target[t]],
                            next_when_reached=label(free[t]) if reached and t < len(free) else None))
    if len(replays) != 208 or any(len(v) != 104 for v in rows.values()) or len(images) != 208:
        raise ValueError("Incomplete replay census")
    summary = {arm: summarize(group) for arm, group in rows.items()}
    result = dict(summary=summary, complete_replays=len(replays),
                  max_replay_drift_nats=max(abs(r["previous"] - r["reconstructed"]) for r in replays),
                  frozen_inputs=saved["inputs"],
                  sources={str(p.relative_to(ROOT)): fingerprint(p.read_bytes())
                           for p in [PUBLIC / "result.json", archive_path, PROTOCOL, Path(__file__).resolve(),
                                     ROOT / "ilm/visual_lm/grounded_ink.py",
                                     ROOT / "scripts/measure_paired_word_binding.py"]},
                  images=images, positions=rows, replay=replays)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        dest = Path(tmp) / OUT.name
        dest.mkdir()
        (dest / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dest.rename(OUT)
    print(json.dumps(summary, indent=2))
    print("Largest absolute replay difference in nats:", result["max_replay_drift_nats"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
