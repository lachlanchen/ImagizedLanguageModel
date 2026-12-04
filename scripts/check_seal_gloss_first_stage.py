"""Count FIT glossary fields fixed by the first-stage intervals before rescoring."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader, digest, dots
from ilm.seal_gloss_search import PAD, SealSearch, _spatial_norms
from scripts.etym import shuowen_codh_source as data
from scripts.replay_seal_gloss_search import FIT, MODEL, ROOT


REPLAY = ROOT / "references/evidence/seal_gloss_search/replay.json"
EXPECTED = "bc05569a82b54d19d850e4f2273f65033d89e5b4b5ce9cb9f869d2283d1895af"


def run():
    assert len(os.sched_getaffinity(0)) == 1 and digest(REPLAY) == EXPECTED
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cohort = json.loads(REPLAY.read_bytes())
    assert digest(MODEL / "fit.json") == cohort["model_sha256"] and digest(FIT) == cohort["fit_roster_sha256"]
    reader = SealReader.load(MODEL)
    index = SealSearch(reader)
    summary = {"open": Counter(), "closed": Counter()}
    rows = []
    with data.crop_archive() as load:
        for item in cohort["rows"]:
            raw = load(item["source_id"])
            assert sha256(raw).hexdigest() == item["input_sha256"]
            mask = canonical(raw)
            signature = sha256(mask.tobytes()).hexdigest()
            assert signature == item["canonical_sha256"]
            fixed, embedding = reader.query_vectors(mask)
            learned = dots(reader.embeddings, embedding)
            partial = (dots(index.occupancy, fixed[:36]) + learned) * .5
            upper = partial + .5 * dots(index.cell_norms, _spatial_norms(fixed)) + PAD
            allowed = reader.hashes != signature
            row = {"input_sha256": item["input_sha256"]}
            for scope, eligible in (("open", allowed), ("closed", allowed & reader.closed)):
                ids = np.flatnonzero(eligible)
                seed = upper[ids].argmax()
                i = ids[seed]
                score = (dots(reader.fixed[[i]], fixed)[0] + learned[i]) * .5
                assert np.count_nonzero(upper[ids] >= score - PAD) == item[scope]["retained"]
                lo, hi = partial[ids] - PAD, upper[ids].copy()
                lo[seed] = max(lo[seed], score - PAD)
                hi[seed] = min(hi[seed], score + PAD)
                assert np.all(lo <= hi)
                earlier = np.maximum.accumulate(np.r_[-np.inf, lo[:-1]])
                plausible = ids[(hi >= lo.max()) & (hi > earlier)]
                assert item[scope]["exact_ties"][0] in plausible
                heads = {reader.rows[j]["head"] for j in plausible}
                glosses = {reader.entries[h]["gloss"] for h in heads}
                counts = summary[scope]
                counts["queries"] += 1
                counts["one_exemplar"] += int(len(plausible) == 1)
                counts["one_head"] += int(len(heads) == 1)
                counts["one_gloss"] += int(len(glosses) == 1)
                counts["one_gloss_multiple_heads"] += int(len(glosses) == 1 and len(heads) > 1)
                row[scope] = dict(possible_addresses=plausible.tolist(), heads=len(heads), glosses=len(glosses))
            rows.append(row)
    return dict(replay_sha256=EXPECTED, script_sha256=digest(Path(__file__)), summary=summary, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
