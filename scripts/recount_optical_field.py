"""Independently read every archived bitmap and count recurring printed word triples."""

from zipfile import ZipFile
import re
import numpy as np

from ilm.visual_lm.optical_field import Alphabet
from scripts.audit_optical_field_output import SAMPLES
from scripts.evaluate_optical_field import ARCHIVE, LIMIT
from scripts.evaluate_passage_selector import read_array
from scripts.prepare_optical_field import EVID, MODEL, put, sha


def main():
    a = Alphabet(np.load(MODEL / "ink.npy", allow_pickle=False))
    decode = {bytes(a.cells[k]): c for c, k in a.text_table().items() if k}
    found = {}
    for arch, arms in (
        (ARCHIVE, ("counts", "all_counts", "short", "long", "exchanged")),
        (SAMPLES, ("6101", "6102", "6103", "6104")),
    ):
        with ZipFile(arch) as z:
            for arm in arms:
                ink = read_array(z, arm + "/pixels")
                off = read_array(z, arm + "/offsets")
                repeat = 0
                leading = 0
                for i, j in zip(off[:-1], off[1:], strict=True):
                    text = "".join(decode[bytes(cell)] for cell in ink[i:j])
                    tokens = list(re.finditer(r"[A-Za-z]+", text))
                    if len(text) == LIMIT and tokens and tokens[-1].end() == LIMIT:
                        tokens.pop()
                    w = [t.group() for t in tokens]
                    grams = list(zip(w, w[1:], w[2:]))
                    repeat += int(len(set(grams)) != len(grams))
                    leading += int(bool(tokens) and tokens[0].start() > 0)
                found[arm] = {
                    "repeated": repeat,
                    "leading_nonletter": leading,
                    "outputs": len(off) - 1,
                }
    put(
        EVID / "repetition_recount.json",
        {
            "raw": found,
            "greedy_sha256": sha(ARCHIVE.read_bytes()),
            "sample_sha256": sha(SAMPLES.read_bytes()),
        },
    )
    print(found)


if __name__ == "__main__":
    main()
