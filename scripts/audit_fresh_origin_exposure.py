"""Count earlier train/held headword exposure for the already sealed fresh roster."""

from scripts.etym.qualify_dictionary_natural_pairs import filehash, norm, records
from scripts.evaluate_visual_clause_split import check, load, write_json
from scripts.prepare_fresh_discourse_origins import OUT, ROOT

SOURCES = OUT / "sources.json"


def run():
    check(SOURCES, "643f142bd4afaf4717add2561f8ff3bbd6a744cf9bb7e93e0f21696f941c3e05")
    roster = {norm(r["head"]): r["row"] for r in load(SOURCES)["sources"]}
    parts = ROOT / "datasets/ilm_etym/pictured_parts/en.jsonl.gz"
    stream = ROOT / "artifacts/dictionary_stream_v1/corpus.json"
    prose = ROOT / "artifacts/pictured_origin_prose_v1"
    paths = [parts, stream, prose / "train.jsonl.gz", prose / "held.jsonl.gz"]
    hits = {
        name: {"train": set(), "held": set()}
        for name in ("pictured_parts", "pictured_prose", "dictionary_stream_qa")
    }

    def add(study, split, head):
        key = norm(head)
        if key in roster:
            hits[study][split].add(roster[key])

    for r in records(parts):
        if r["split"] not in ("train", "test"):
            raise ValueError("Unknown pictured-part split")
        add("pictured_parts", "train" if r["split"] == "train" else "held", r["word"])
    for split in ("train", "held"):
        for r in records(prose / (split + ".jsonl.gz")):
            add("pictured_prose", split, r["head"])
    for r in load(stream)["qa"]:
        if r["lang"] == "en":
            add("dictionary_stream_qa", "held" if r["held"] else "train", r["head"])
    receipt = dict(
        roster_sha256=filehash(SOURCES),
        files={str(p.relative_to(ROOT)): filehash(p) for p in paths},
        scope="Exact normalized selected headwords in earlier task rosters. The same word can have another sense. LM substring exposure and other pretraining are not measured.",
        rows={
            study: {split: sorted(rows) for split, rows in sides.items()}
            for study, sides in hits.items()
        },
    )
    write_json(OUT / "earlier_headwords.json", receipt)
    print(
        {
            name: {s: len(rows) for s, rows in sides.items()}
            for name, sides in hits.items()
        }
    )


if __name__ == "__main__":
    run()
