"""Fit matched minimal and contextual visual passage models."""

from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from ilm.visual_lm.reason_passage import boundary_features, ink_id, matrix
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    QUESTION,
    ROOT,
    SEED,
    digest,
    records,
    runs,
    silver,
)

MODELS = ROOT / "models/visual_reason_passage"
RESULT = ROOT / "references/evidence/visual_reason_passage_v1"
WORK = ROOT / "artifacts/visual_reason_passage_v1"
SENTENCE = re.compile(r"""\n+|(?<=[.!?])\s+|(?<=[.!?]["”’')\]])\s+""")
WORD = re.compile(r"\S+")


def gold(row):
    text = row["source"]
    lo, hi = row["span"]
    separations = list(SENTENCE.finditer(text))
    # The stored reason sometimes spans abbreviation boundaries. Keep the entire reason.
    before = [m.end() for m in separations if m.end() <= lo]
    after = [m.start() for m in separations if m.start() >= hi]
    ext = (max(before, default=0), min(after, default=len(text)))
    spans = list(WORD.finditer(text))

    def bounds(a, b):
        ii = [i for i, m in enumerate(spans) if m.start() < b and m.end() > a]
        return ii[0], ii[-1]

    return (
        bounds(lo, hi),
        bounds(*ext),
        sum(
            bool(text[x:y].strip())
            for x, y in zip(
                [0] + [m.end() for m in separations],
                [m.start() for m in separations] + [len(text)],
            )
        ),
    )


def train():
    if (RESULT / "fit.json").exists() or list(MODELS.glob("*.npz")):
        raise FileExistsError("Keep existing fits")
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    blocked = {r["source_sha"] for r in records(LABELS) if r["status"] == "quarantine"}
    data = [
        r
        for r in records(DATA)
        if r["split"] == "train" and r["source_sha"] not in blocked
    ]
    assert len(data) == 662
    features = []
    targets = []
    for r in data:
        words = runs(r["source"])
        assert len(words) == len(r["source"].split())
        features.extend(boundary_features(words, runs(r["head"])))
        a, b, _ = gold(r)
        targets.extend([[i == j for j in (*a, *b)] for i in range(len(words))])
    X = matrix(features)
    del features
    labels = np.array(targets)
    arms = {}
    for k, arm in enumerate(("minimal", "contextual")):
        coefs, bias = [], []
        for j in range(2):
            net = LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                C=8,
                max_iter=250,
                random_state=SEED,
            )
            net.fit(X, labels[:, 2 * k + j])
            coefs.append(net.coef_[0])
            bias.append(net.intercept_[0])
        path = MODELS / (arm + ".npz")
        np.savez_compressed(
            path,
            coef=np.stack(coefs),
            bias=np.array(bias),
            question=ink_id(b"".join(runs(QUESTION))),
        )
        arms[arm] = digest(path)
    receipt = dict(
        arms=arms,
        words=X.shape[0],
        entries=len(data),
        source=digest(DATA),
        criteria=digest(ROOT / "references/visual_reason_passage_protocol.md"),
        parameters_per_arm=2 * 65537,
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (RESULT / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    train()
