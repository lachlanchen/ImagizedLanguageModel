"""Export the first correct and first incorrect original sibling assignment on each split."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from ilm.definition_count import Model
from scripts.compare_definition_count_same_base import OUT
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.match_count_definitions import match
from scripts.train_definition_count import FIT, source_image

PIN = "95c8b8886ead55077fe91852eca6bf5786e0e233a8dcc26b2e0ec4ef189453f3"
DEST = FIT / "examples/same-base"


def export():
    if DEST.exists():
        raise FileExistsError(DEST)
    result = old.read(OUT / "result.json", PIN)
    path = OUT / "pairs.jsonl.gz"
    old.check(old.sha(path) == result["files"][path.name], "Different pair ledger")
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    model = Model.load(FIT, "ordered")
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        folder = Path(tmp) / "examples"
        folder.mkdir()
        for split in data.SPLITS:
            sources = {r["id"]:r for r in data.sources(split)}
            for kind, group in result["splits"][split]["first_group"].items():
                r = next(r for r in rows if r["split"] == split and r["group"] == group)
                pages = [source_image(sources[i]) for i in r["ids"]]
                meanings = [ink.answer(t) for t in r["first_senses"]]
                old.check([old.digest(p) for p in pages] == r["sources"] and
                          [old.digest(p) for p in meanings] == r["targets"], "Different pictures")
                report = match(model, pages, meanings, explain=True)
                old.check(report["bits_by_source_and_definition"] == r["arms"]["ordered"]["matrix"],
                          "Different original scores")
                terms = [word["input_order_advantage_bits"] for definition in report["word_scores_by_definition"]
                         for word in definition]
                old.check(abs(sum(terms)-report["input_order_advantage_bits"]) < 1e-9, "Different word decomposition")
                example = folder / f"{split}-{kind}"
                example.mkdir()
                for i, (page, target) in enumerate(zip(pages, meanings),1):
                    (example/f"source-{i}.png").write_bytes(page)
                    (example/f"definition-{i}.png").write_bytes(target)
                record = dict(group=group, heads=r["heads"], source_sha256=r["sources"],
                              definition_sha256=r["targets"], reference_order=[1,2], **report)
                (example/"result.json").write_text(json.dumps(record,indent=2)+"\n")
        folder.rename(DEST)


if __name__ == "__main__":
    export()
