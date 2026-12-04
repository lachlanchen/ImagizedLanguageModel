"""Emit a Lean fixture from the first FIT target with two disjoint derivations."""

import gzip
import json
from itertools import islice

from ilm.tla_phrase_writer import PhraseWriter
from scripts.etym import tla_translation_data as data


def export():
    directory = data.ROOT / "models/tla_phrase_writer"
    assert data.file_hash(directory / "fit.json") == (
        "b09fdc35f99777f5812aa255c778d74da49830525a9eea6d7a0ac7d513351cae"
    )
    receipt = data.ROOT / "references/evidence/tla_phrase_capacity/fit_replay.json.gz"
    assert (
        data.file_hash(receipt)
        == "9359654fc17f99b4d614aff3ba4c9391e9fa8047a642f573e22a406d0c990158"
    )
    with gzip.open(receipt) as f:
        replay = json.load(f)
    assert data.file_hash(data.RECEIPT) == replay["preparation_sha256"]
    i, entry = next(
        (i, r)
        for i, r in enumerate(replay["rows"])
        if r["context"]["exact"]
        and r["ink"]["exact"]
        and not r["common_phrases"]["matching_paths"]
    )
    row = next(islice(data.train(), i, i + 1))
    assert entry["id"] == row.id
    palette = data.train_palette()
    image = data.pack(row.source, palette)
    assert data.H(image) == entry["source_png_sha256"]
    writer = PhraseWriter.load(directory)
    word_ids = {word: i for i, word in enumerate(writer.target_words)}
    target = [word_ids[w] for w in row.target]
    assert (
        data.H(data.pack(writer.expand(target), palette)) == entry["target_png_sha256"]
    )
    print("import IlmTheory.PhraseCapacity\n\nopen IlmTheory.PhraseCapacity\n")
    print(f"/- {row.id} in the first 32 FIT rows. The target and both complete")
    print("   pre-beam edge tables use the writer's ordered German slot IDs. -/")
    n = entry["source_words"]
    for mode in ("context", "ink"):
        layers = writer.lattice(image, mode)["edges"]
        assert len(layers) == n
        print(f"private def {mode}Rows : List (List (Edge Nat)) := [")
        print("  [],")
        for remaining, layer in enumerate(reversed(layers), 1):
            assert all(
                e["start"] == n - remaining and e["start"] < e["end"] <= n
                for e in layer
            )
            edges = [f"({n-e['end']}, {e['target_ids']})" for e in layer]
            last = "]" if remaining == n else ","
            print("  [" + ", ".join(edges) + "]" + last)
        print(
            f"\nprivate def {mode}Graph : Graph Nat := fun i => ({mode}Rows[i]?).getD []\n"
        )
    print(f"private def target : List Nat := {target}\n")
    print("set_option maxRecDepth 10000")
    print("set_option maxHeartbeats 1000000\n")
    print(f"example : accepts contextGraph Prod.snd {n} target = true := by decide")
    print(f"example : accepts inkGraph Prod.snd {n} target = true := by decide")
    print(
        f"example : accepts (shared contextGraph inkGraph) Prod.snd {n} target = false := by decide"
    )


if __name__ == "__main__":
    export()
