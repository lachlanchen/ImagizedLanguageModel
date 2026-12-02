"""CPU replay from original book print through the deployed causal passage writer."""

from zipfile import ZipFile
import numpy as np
import torch
from scripts.prepare_causal_book_words import WORK, PUB, old
from scripts.evaluate_causal_book_words import ARCHIVE, FRESH, load_table
from scripts.evaluate_passage_selector import read_ink, read_array
from scripts.figure_passage_selector import join_words
from ilm.visual_lm.causal_book_words import CausalBookWriter


def main():
    torch.set_num_threads(2)
    forms = old.base.read(WORK / "forms.json")
    ink = old.base.Ink()
    checks = []
    with ZipFile(ARCHIVE) as z:
        for arm in ("dense", "endpoint"):
            writer = CausalBookWriter(arm)
            for name in FRESH:
                tab = load_table(name)
                texts = old.base.read(WORK / (name + "-sources.json"))
                for long, mode in [(False, arm)] + (
                    [(True, "long")] if arm == "dense" else []
                ):
                    key = name + "/" + mode
                    indices = read_array(z, key + "/indices")
                    end = read_array(z, key + "/stops")
                    horizon = 12 if long else 3
                    outputs = [
                        read_ink(z, key + f"/word{j}") for j in range(1, horizon + 1)
                    ]
                    for k in np.linspace(0, len(indices) - 1, 4 if long else 24).astype(
                        int
                    ):
                        i = indices[k]
                        raw = ink.encode(texts[i])
                        img = ink.array()[raw]
                        words, gaps = writer.face.scan(img)
                        valid = tab["source"][i] != 0
                        assert (
                            words
                            == [
                                writer.face.ids(forms[n])
                                for n in tab["source"][i, valid]
                            ]
                            and gaps == tab["marks"][i, valid].tolist()
                        )
                        pred, stop = writer.write(img, bool(tab["task"][i]), horizon)
                        expected = join_words([r[k] for r in outputs])
                        checks.append(
                            dict(
                                split=name,
                                mode=mode,
                                row=int(i),
                                pixels=bool(np.array_equal(expected, pred)),
                                stop=bool(stop == (end[k] > 0)),
                            )
                        )
    old.base.dump(
        PUB / "replay.json",
        dict(
            archive=old.base.sha(ARCHIVE),
            checks=checks,
            passed=all(x["pixels"] and x["stop"] for x in checks),
        ),
    )
    print(
        "Matched",
        sum(r["pixels"] and r["stop"] for r in checks),
        "of",
        len(checks),
        flush=True,
    )


if __name__ == "__main__":
    main()
