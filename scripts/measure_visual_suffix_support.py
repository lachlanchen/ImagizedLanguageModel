"""Count which reference word images become possible after a one-cell visual crop."""

from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

from ilm.visual_lm.natural_reason import CELL, read_runs
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    MODELS,
    QUESTION,
    RESULT,
    development,
    digest,
    page,
    records,
    runs,
    silver,
)
from scripts.test_natural_reason_writer import store


def measure(rows, atlas):
    totals = Counter()
    cases = []
    for source, answer in rows:
        lines = read_runs(page(source))
        visible = {w for line in lines for w in line}.union(runs(QUESTION))
        prefixes = {w[: -(CELL**2)] for w in visible if len(w) > CELL**2}
        outputs = runs(answer)
        old = visible | atlas
        new = old | prefixes
        changed = [i for i, w in enumerate(outputs) if w not in old and w in new]
        examples = []
        if changed:
            # Keep only original ink identifiers. The actual crop can be independently replayed.
            idx = changed[-1]
            part = outputs[idx]
            parents = sorted(
                {sha256(w).hexdigest() for w in visible if w[: -(CELL**2)] == part}
            )
            examples.append(
                dict(position=idx, target=sha256(part).hexdigest(), parents=parents)
            )
        c = dict(
            cases=1,
            target_positions=len(outputs),
            available_before=sum(w in old for w in outputs),
            available_after=sum(w in new for w in outputs),
            end_before=int(outputs[-1] in old),
            end_after=int(outputs[-1] in new),
            whole_before=int(all(w in old for w in outputs)),
            whole_after=int(all(w in new for w in outputs)),
            added_distinct_per_page=len(prefixes - old),
            copy_only_before=sum(w in visible for w in outputs),
            copy_only_after=sum(w in visible or w in prefixes for w in outputs),
        )
        totals.update(c)
        cases.append(
            dict(
                head=source["head"],
                source_sha=source["source_sha"],
                counts=c,
                examples=examples,
            )
        )
    return dict(total=dict(totals), cases=cases)


def main():
    file = RESULT / "suffix_support.json"
    if file.exists():
        raise FileExistsError(file)
    with ZipFile(MODELS / "atlas.zip") as z:
        atlas = {z.read(k) for k in z.namelist()}
    dev = measure([(r, silver(r)) for r in development()], atlas)
    source = {r["source_sha"]: r for r in records(DATA) if r["split"] == "train"}
    train = measure(
        [
            (source[r["source_sha"]], r["answer"])
            for r in records(LABELS)
            if r["answer"]
        ],
        atlas,
    )
    assert len(train["cases"]) == 31 and dev["total"]["end_before"] == 5
    store(
        file,
        dict(
            development=dev,
            editorial_training=train,
            atlas=digest(MODELS / "atlas.zip"),
            original_trial=digest(RESULT / "result.json"),
        ),
    )
    print(dev["total"])
    print(train["total"])


if __name__ == "__main__":
    main()
