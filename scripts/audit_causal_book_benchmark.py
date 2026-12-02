"""Join original and new LAMBADA pixels by source index and compare the archived salience rule."""

from zipfile import ZipFile
import numpy as np
from scripts.evaluate_passage_selector import ARCHIVE as previous, read_ink, read_array
from scripts.evaluate_causal_book_words import ARCHIVE, load_table
from scripts.prepare_causal_book_words import PUB, old
from scripts.score_passage_selector import bounds, exact


def main():
    table = load_table("old_lambada")
    with ZipFile(ARCHIVE) as z, ZipFile(previous) as prior:
        groups = read_array(prior, "lambada/group")
        assert np.array_equal(groups, table["group"])
        gold = read_ink(z, "old_lambada/gold1")
        assert exact(gold, read_ink(prior, "lambada/gold0")).all()
        assert exact(
            read_ink(z, "old_lambada/released/word1"), read_ink(prior, "lambada/intact")
        ).all()
        dense = exact(read_ink(z, "old_lambada/dense/word1"), gold)
        frequency = exact(read_ink(prior, "lambada/salience"), gold)
        within = (table["source"] == table["target"][:, 0, None]).any(1)
        assert frequency.sum() == 662
        out = dict(
            rows=len(dense),
            dense=int(dense.sum()),
            salience=int(frequency.sum()),
            gained=int((dense & ~frequency).sum()),
            lost=int((~dense & frequency).sum()),
            absent=int((dense & ~within).sum()),
            n_absent=int((~within).sum()),
            difference_ci=bounds(dense, frequency, groups),
        )
    old.base.dump(
        PUB / "lambada.json",
        dict(current=old.base.sha(ARCHIVE), previous=old.base.sha(previous), **out),
    )
    print(out)


if __name__ == "__main__":
    main()
