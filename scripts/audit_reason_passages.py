"""Independently recover each fitted best interval by enumerating all pairs."""

from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image
from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.reason_passage import boundary_features, matrix
from scripts.train_reason_passages import RESULT, MODELS, ROOT
from scripts.natural_reason_data import digest
from scripts.test_natural_reason_writer import store


def audit():
    dest = RESULT / "interval_audit.json"
    if dest.exists():
        raise FileExistsError(dest)
    archive = (
        ROOT / "publication/ilm-nature/evidence/visual_reason_passage_v1_outputs.zip"
    )
    records = json.loads((RESULT / "outputs.json").read_text())["entries"]
    counts = {}
    with ZipFile(archive) as z:
        for arm in ("minimal", "contextual"):
            cases = intervals = 0
            with np.load(MODELS / (arm + ".npz")) as weights:
                for r in records:
                    if r["arm"] != arm:
                        continue
                    with Image.open(BytesIO(z.read(f'{r["case"]:02d}/page.png'))) as im:
                        head, *lines = read_runs(im)
                    words = [w for line in lines for w in line]
                    X = matrix(boundary_features(words, head))
                    s, e = (X @ weights["coef"].T + weights["bias"]).T
                    # Enumerate by end, then by start, to reproduce the stated ties.
                    pairs = [(i, j) for j in range(len(words)) for i in range(j + 1)]
                    i, j = max(pairs, key=lambda ij: s[ij[0]] + e[ij[1]])
                    with Image.open(BytesIO(z.read(r["member"]))) as im:
                        original = [w for row in read_runs(im) for w in row]
                    if r["predicted"] != [i, j] or original != words[i : j + 1]:
                        raise ValueError(f'{arm}: {r["head"]}')
                    cases += 1
                    intervals += len(pairs)
            counts[arm] = dict(cases=cases, intervals=intervals)
    store(dest, dict(checked=counts, archive=digest(archive)))


if __name__ == "__main__":
    audit()
