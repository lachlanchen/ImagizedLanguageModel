"""Hold the fitted optical edit inventory fixed and remove the question from program selection."""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import time
from zipfile import ZipFile

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.nice(10)

from PIL import Image
from ilm.visual_lm.word_derivation import DEFAULT, Relation, WordDerivation, surface
from scripts.fit_grounded_ink_writer import digest, store, ROOT
from scripts.fit_optical_word_derivation import WORK, PUBLIC, optid


def main():
    out = PUBLIC / "question_control.json"
    if out.exists():
        raise FileExistsError(out)
    signal.alarm(300)
    t = time.monotonic()
    original = json.loads((PUBLIC / "result.json").read_bytes())
    for name in ("grades.json", "surfaces.zip"):
        if digest(WORK / name) != original["private_sha256"][name]:
            raise ValueError(f"Incorrect original evidence {name}")
    if digest(DEFAULT) != original["fit"]["weights"]:
        raise ValueError("Changed optical model")
    fitted = WordDerivation.load(DEFAULT)
    pooled = Relation()
    for rel in fitted.relations.values():
        for ctx, votes in rel.counts.items():
            pooled.counts[ctx].update(votes)
    counts = defaultdict(Counter)
    cases = defaultdict(dict)
    grades = json.loads((WORK / "grades.json").read_text())
    with ZipFile(WORK / "surfaces.zip") as z:

        @lru_cache(maxsize=4096)
        def bitmap(h):
            with Image.open(BytesIO(z.read(h + ".png"))) as im:
                word = surface(im)
            assert optid(word) == h
            return word

        @lru_cache(maxsize=4096)
        def from_head(h):
            return optid(pooled.choose(bitmap(h))[0])

        for g in grades:
            h, key, targets = g["head"], g["key"], set(g["targets"])
            y = optid(fitted.predict(bitmap(h), bitmap(key)))
            assert y == g["predicted"]["program"]
            no_key = from_head(h)
            hit, control = y in targets, no_key in targets
            for split in ["all", "novel"] if g["novel"] else ["all"]:
                for label in ("pooled", g["source"], g["relation"]):
                    c = counts[label + "/" + split]
                    c.update(
                        cases=1,
                        keyed=hit,
                        without_key=control,
                        gains=hit and not control,
                        losses=control and not hit,
                        changed=y != no_key,
                    )
            cases[g["source"], h][g["relation"]] = (
                y,
                no_key,
                targets,
                g["all_targets_unseen"],
            )
    pairs = Counter()
    for rows in cases.values():
        if "base" not in rows or "suffix" not in rows:
            continue
        a, b = rows["base"], rows["suffix"]
        if a[2] & b[2]:
            continue
        assert a[1] == b[1]
        both = a[0] in a[2] and b[0] in b[2]
        control = a[1] in a[2] and b[1] in b[2]
        assert not control
        pairs.update(
            eligible=1,
            correct_keyed=both,
            correct_without_key=control,
            correct_with_unseen_target=both and (a[3] or b[3]),
        )
    res = dict(
        counts=dict(counts),
        base_and_suffix=dict(pairs),
        seconds=time.monotonic() - t,
        source=digest(PUBLIC / "result.json"),
        protocol=digest(ROOT / "references/word_derivation_question_control.md"),
        code=digest(Path(__file__)),
    )
    assert counts["pooled/all"]["keyed"] == original["pooled"]["correct"]["program"]
    store(out, res)
    print(json.dumps([counts["pooled/all"], counts["pooled/novel"], dict(pairs)]))


if __name__ == "__main__":
    main()
