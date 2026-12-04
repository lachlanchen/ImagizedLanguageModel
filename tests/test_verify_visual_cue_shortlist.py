import hashlib
import io
import math

import numpy as np
from PIL import Image

from scripts.verify_visual_cue_shortlist import rank_mass, summarize, word_runs


def test_native_boundaries_and_eos():
    # Distinct synthetic keys for A, a and one delimiter.
    levels = [1, 2, 0, 1, 0, 2]
    keys = [hashlib.sha256(bytes([v]) * 1024).hexdigest() for v in range(3)]
    image = Image.fromarray(np.tile(np.repeat(255 - np.array(levels, dtype=np.uint8), 32), (32, 1)))
    out = io.BytesIO()
    image.save(out, format="PNG")
    png = out.getvalue()
    assert word_runs(png, hashlib.sha256(png).hexdigest(), set(keys[1:])) == {
        (keys[1], keys[2]), (keys[1],), (keys[2],)
    }


def test_underflow_ties_and_temperature():
    logits = np.array([600, -600, -600, -600], dtype=np.float32)
    rank, mass = rank_mass(logits, [2, 3])
    assert rank == 3
    assert math.isclose(mass, math.log(2) - 2400, abs_tol=1e-12)
    assert rank_mass(logits, [0, 1, 2, 3]) == (1, 0.0)


def test_paired_sign_and_ineligible_denominators():
    hit = {"indices": [1], "own_rank": 1, "mate_rank": 9, "own_log_mass": -1.0, "mate_log_mass": -3.0}
    miss = {"indices": []}
    result = summarize([[hit, hit], [hit, miss], [miss, miss]])
    assert result["inventory_pairs"] == 1
    assert result["by_k"]["8"]["own"] == {"queries": 3, "both": 1}
    assert result["by_k"]["8"]["mate"] == {"queries": 0, "both": 0}
    assert result["by_k"]["4500"]["mate"] == {"queries": 3, "both": 1}
    assert result["paired_log_mass"]["ci95"] == [2.0, 2.0]
