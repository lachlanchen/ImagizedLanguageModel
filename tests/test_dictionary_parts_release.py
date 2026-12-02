"""Keep the public splits and the trained reader tied to the paper's original rasters."""

from collections import Counter
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from scripts.etym.dictionary_parts import RELEASE, ROOT, read_json, sha, split_of
from scripts.write_dictionary_part import Reader


def test_held_parts_have_train_support_and_disjoint_families():
    stats = json.loads((RELEASE / "stats.json").read_text())
    for domain in ("en", "zh"):
        path = RELEASE / f"{domain}.jsonl.gz"
        rows = list(read_json(path))
        assert sha(path) == stats[domain]["sha256"]
        assert len({r["word"] for r in rows}) == len(rows) == stats[domain]["rows"]
        assert Counter(r["split"] for r in rows) == stats[domain]["split"]
        support = Counter(r["part"] for r in rows if r["split"] == "train")
        assert len(support) == stats[domain]["labels"]
        for row in rows:
            assert row["split"] == split_of(domain, row["family"])
            assert support[row["part"]] >= 8 and row["source_ids"]
            if domain == "en":
                assert row["word"] == row["family"] + row["part"]
            else:
                assert row["family"] == row["word"] and len(row["word"]) == 1


def test_release_predicts_each_published_example_from_its_archived_pixels():
    evidence = ROOT / "references/evidence/dictionary_parts_v1/figure.json"
    data = json.loads(evidence.read_text())
    path = ROOT / "publication/ilm-nature/evidence/dictionary_typeface_answers.zip"
    reader = Reader("two_faces")
    seen = set()
    with ZipFile(path) as archive:

        def pixels(key):
            with archive.open(f"ink/{key}.png") as fp, Image.open(fp) as im:
                return 255 - np.asarray(im.convert("L"))

        with torch.inference_mode():
            for row in data["examples"]:
                domain = row["condition"].split("-")[0]
                output = reader.write(pixels(row["source"])[None], domain)[0]
                assert np.array_equal(output, pixels(row["two_faces"]))
                seen.add((domain, np.array_equal(output, pixels(row["reference"]))))
    assert seen == {("en", True), ("en", False), ("zh", True), ("zh", False)}
