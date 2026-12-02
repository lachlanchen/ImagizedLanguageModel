"""Check order-free invariance and stored clause probabilities on the complete trial repertoire."""

from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm.visual_lm.finite_subject import FiniteSubject
from ilm.visual_lm.reviewed_span_choice import ReviewedWriter, candidates
from scripts.fit_finite_subject_writer import PUBLIC, WEIGHTS, CHOOSER
from scripts.train_discourse_twins import digest, save_json


def main():
    out = PUBLIC / "probability_replay.json"
    if out.exists():
        raise FileExistsError(out)
    fit = json.loads((PUBLIC / "fit.json").read_bytes())
    if digest(WEIGHTS) != fit["weights"] or digest(CHOOSER) != fit["chooser"]:
        raise ValueError("Frozen weights changed")
    model = FiniteSubject.load(WEIGHTS)
    parent = ReviewedWriter(CHOOSER)
    n = 0
    groups_total = 0
    pooled_gap = 0.0
    ordered_gap = []
    saved_error = 0.0
    with ZipFile(PUBLIC / "answers.zip") as archive:
        for row in json.loads((PUBLIC / "emissions.json").read_bytes()):
            with Image.open(BytesIO(archive.read(row["source"] + ".png"))) as page:
                ids, ink = parent.encode_page(page)
            options = list(candidates(parent.parent.grammar, ids))
            for (rule, groups), c in zip(options, row["candidates"], strict=True):
                if rule != c["rule"]:
                    raise ValueError("Changed repertoire")
                n += 1
                for k, g in enumerate(groups):
                    words = tuple(ink[w] for w in g)
                    for label in ("pooled", "ordered"):
                        forward = model.posterior(words, ordered=label == "ordered")
                        reversed_ = model.posterior(
                            words[::-1], ordered=label == "ordered"
                        )
                        saved_error = max(saved_error, abs(forward - c[label][k]))
                        if label == "pooled":
                            pooled_gap = max(pooled_gap, abs(forward - reversed_))
                        else:
                            ordered_gap.append(abs(forward - reversed_))
                    groups_total += 1
    if saved_error >= 1e-10 or pooled_gap >= 1e-10:
        raise ArithmeticError("Stored or order-free probability differs")
    save_json(
        out,
        dict(
            families=32,
            options=n,
            clauses=groups_total,
            stored_max_abs_error=saved_error,
            pooled_reversal_max=pooled_gap,
            ordered_reversal_median=float(np.median(ordered_gap)),
            ordered_reversal_max=max(ordered_gap),
            ordered_changes_above_one_percent=sum(v > 0.01 for v in ordered_gap),
            receipt=digest(PUBLIC / "fit.json"),
        ),
    )
    print(out.read_text())


if __name__ == "__main__":
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    main()
