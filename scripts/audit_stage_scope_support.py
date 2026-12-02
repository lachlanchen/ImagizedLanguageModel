"""Count supervision available for named examples in the actual pictured training bank."""

from collections import Counter
from functools import lru_cache

from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from scripts.author_shared_stage_requests import OUT
from scripts.train_page_inventory import TYPES, pixels, sha, write_json
from scripts.train_pictured_modifiers import requests
from scripts.train_shared_stage_reader import DEST


def main():
    path = OUT / "training_support.json"
    if path.exists():
        raise FileExistsError(path)
    training = requests()
    reader = ModifierReader.load(DEST / "shared-stage.npz")

    @lru_cache(None)
    def glyph(c):
        return ink_ids(pixels(c))[0]

    counts = Counter()
    sizes = Counter()
    for i, (q, action) in enumerate(training.items()):
        ids = tuple(map(glyph, q))
        if i % 149 == 0:
            assert ink_ids(pixels(q)) == ids
        seq = reader.segment(ids)
        fields = {x for x in seq if x < 0}
        lang = ("en", "zh")[action // 6]
        op = TYPES[action % 6]
        counts[lang, op, len(fields)] += 1
        if len(fields) >= 2:
            sizes[lang, "all"] += 1
            sizes[lang, "full"] += op == "full"
            sizes[lang, "single"] += action % 6 >= 3
    assert sum(counts.values()) == 4646
    result = {
        l: {op: [counts[l, op, n] for n in range(4)] for op in TYPES}
        for l in ("en", "zh")
    }
    many = {
        l: {k: sizes[l, k] for k in ("all", "full", "single")} for l in ("en", "zh")
    }
    write_json(
        path,
        dict(
            by_distinct_names=result,
            at_least_two=many,
            bank=sha(OUT / "fit.json"),
            questions=len(training),
        ),
    )
    print(many)


if __name__ == "__main__":
    main()
