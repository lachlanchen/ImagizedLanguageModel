"""Separate the frozen neural stop decision from the counted writer's ink choice."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import statistics
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np
import torch

from scripts import evaluate_ordered_translation_candidates as original

ROOT = original.ROOT
DEST = ROOT / "references/evidence/ordered_translation_stop"
RECEIPT = "e53ebf9687a026e51950ad44bcc28bb090c25a652950f1ffdbaf5851ba2c7786"


def stopped_path(law, remaining):
    prefix = b""
    base_prefix = law.share
    for j, slot in enumerate(law.base):
        if int(slot.argmax()) == 0:
            return prefix, "eos"
        if j == remaining:
            return prefix, "cap"
        mass = base_prefix * slot
        for path, weight in zip(law.paths, law.weights):
            if len(path) > j and path.startswith(prefix):
                mass[path[j]] += weight
        chosen = int(np.argmax(mass[1:])) + 1
        prefix += bytes([chosen])
        base_prefix *= slot[chosen]
    return prefix, None


def free(rt, state, table):
    history = original.History(rt, state)
    while True:
        base = history.probabilities()
        _, paths, count = table.lookup(history.drawn[-4:])
        law = original.laws(paths, count, base, table.prior)["joined"]
        path, stop = stopped_path(law, original.LIMIT - len(history.drawn))
        if stop is not None:
            return history.drawn + path, stop
        history.append(path)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(os.sched_getaffinity(0)) != 1 or DEST.exists():
        raise RuntimeError("Run once under a single CPU affinity")
    start, cpu = monotonic(), process_time()
    old = original.DEST
    if original.digest(old / "result.json") != RECEIPT:
        raise ValueError("Wrong baseline receipt")
    prior = original.read_json(old / "result.json")
    for root, mapping in ((ROOT, prior["pins"]), (old, prior["files"])):
        for name, h in mapping.items():
            if original.digest(root / name) != h:
                raise ValueError("Changed original " + name)
    for name, h in original.read_json(original.MODEL / "fit.json")["files"].items():
        if original.digest(original.MODEL / name) != h:
            raise ValueError("Changed frozen model")
    with gzip.open(old / "cases.jsonl.gz", "rt") as f:
        ledger = [json.loads(s) for s in f]
    rt = original.BlockTranslator.load(original.MODEL)
    chosen, support, why = original.split_rows(rt)
    table = original.Counts(support, len(rt.labels))
    del support
    if (
        dict(why) != prior["exclusion_intersections"]
        or table.info != prior["count_table"]
        or [r.id for r in chosen] != prior["selection"]
    ):
        raise ValueError("Selection or count bank changed")
    photos = set()
    rows = []
    first = None
    with TemporaryDirectory(dir=DEST.parent) as tmp, ZipFile(
        old / "pixels.zip"
    ) as previous:
        stage = Path(tmp) / "evidence"
        stage.mkdir()
        with ZipFile(stage / "pixels.zip", "w") as outputs:
            for selected, row in zip(chosen, ledger, strict=True):
                if selected.id != row["id"]:
                    raise ValueError("Query order differs")
                raw = previous.read(row["source"] + ".png")
                expected = previous.read(row["target"] + ".png")
                if (
                    expected != rt._draw(selected.en)
                    or sha256(raw).hexdigest() != row["source"]
                ):
                    raise ValueError("Query image differs")
                stream, stop = free(rt, rt.condition(raw), table)
                answer = rt._draw(stream)
                key = sha256(answer).hexdigest()
                if key not in photos:
                    photos.add(key)
                    outputs.writestr(key + ".png", answer)
                baseline = row["free"]
                if bool(stream) != bool(baseline["neural"]["length"]):
                    raise ValueError("Initial neural decision differs")
                new = dict(
                    png=key,
                    length=len(stream),
                    stop=stop,
                    exact=answer == expected and stop == "eos",
                )
                current = dict(
                    id=selected.id,
                    source=row["source"],
                    target=row["target"],
                    neural=baseline["neural"],
                    joined=baseline["joined"],
                    neural_stop=new,
                )
                rows.append(current)
                if first is None and not baseline["joined"]["length"] and stream:
                    first = selected.id
                    with ZipFile(stage / "first_repaired.zip", "w") as specimen:
                        specimen.writestr(
                            "case.json", json.dumps(current, indent=2) + "\n"
                        )
                        specimen.writestr("source.png", raw)
                        specimen.writestr("target.png", expected)
                        specimen.writestr("neural_stop.png", answer)
                        for arm in ("neural", "joined"):
                            specimen.writestr(
                                arm + ".png",
                                previous.read(baseline[arm]["png"] + ".png"),
                            )
        arms = {}
        paired = {}
        for arm in ("neural_stop", "neural", "joined"):
            a = [r[arm] for r in rows]
            arms[arm] = dict(
                exact=sum(v["exact"] for v in a),
                empty=sum(v["length"] == 0 for v in a),
                median_length=statistics.median(v["length"] for v in a),
                stops=dict(Counter(v["stop"] for v in a)),
                distinct=len({v["png"] for v in a}),
            )
            if arm != "neural_stop":
                counts = Counter(dict(gain=0, loss=0, both=0, neither=0))
                first_exact = dict(gain=None, loss=None)
                for r in rows:
                    new, former = r["neural_stop"]["exact"], r[arm]["exact"]
                    outcome = (
                        "both"
                        if new and former
                        else "gain"
                        if new
                        else "loss"
                        if former
                        else "neither"
                    )
                    counts[outcome] += 1
                    if outcome in first_exact and first_exact[outcome] is None:
                        first_exact[outcome] = r["id"]
                paired[arm] = dict(**counts, first=first_exact)
        result = dict(
            original_sha256=RECEIPT,
            protocol_sha256=original.digest(
                ROOT / "references/ordered_translation_stop_protocol.md"
            ),
            script_sha256=original.digest(Path(__file__)),
            arms=arms,
            paired=paired,
            first_repaired=first,
            repaired_empties=sum(
                r["joined"]["length"] == 0 and r["neural_stop"]["length"] > 0
                for r in rows
            ),
            wall_seconds=monotonic() - start,
            cpu_seconds=process_time() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            files={p.name: original.digest(p) for p in stage.iterdir()},
            cases=rows,
        )
        (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(DEST)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    run()
