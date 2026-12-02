"""Answer a pictured etymology request with a new image using the origin-prose writer."""

import argparse
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.origin_prose import OriginProseWriter, PageInventoryWriter
from scripts.write_lexical_clause import read_page

WEIGHT = (
    Path(__file__).resolve().parents[1]
    / "models/pictured_origin_prose/repeated.safetensors"
)


def load(path=WEIGHT):
    with safe_open(str(path), framework="pt") as file:
        metadata = file.metadata()
        access = metadata["access"]
    if access not in ("once", "repeated"):
        raise ValueError("Unknown evidence access")
    state = load_file(str(path))
    if "inventory" in metadata:
        if metadata["inventory"] not in ("on", "off") or access != "repeated":
            raise ValueError("Unknown page-inventory checkpoint")
        net = PageInventoryWriter(state["atlas"], metadata["inventory"] == "on")
    else:
        net = OriginProseWriter(state["atlas"], access == "repeated")
    net.load_state_dict(state)
    return net.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("page", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--question", type=Path, help="Horizontal strip of pictured glyphs"
    )
    group.add_argument(
        "--question-text", help="Print the question using the training typeface"
    )
    p.add_argument("--weights", type=Path, help="Origin writer checkpoint")
    p.add_argument("--question-reader", type=Path, help="Optional trained four-intent optical reader")
    a = p.parse_args()
    torch.set_num_threads(1)
    _, keys, values = read_page(a.page)
    if a.question is None:
        from scripts.write_dictionary_stream import rendered

        q = rendered(a.question_text)
    else:
        q = read_strip(a.question)
    weights = a.weights or WEIGHT
    if a.question_reader:
        from ilm.visual_lm.optical_question import load_router
        reader, cues = load_router(a.question_reader)
        q = cues[reader.choose(q)]
        weights = a.weights or WEIGHT.parents[1] / "evidenced_origin/supported_narrow.safetensors"
    y, actions = load(weights).write(q, keys, values)
    if not len(y):
        raise SystemExit("The writer returned an empty reply.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    strip(y).save(a.output)
    print(f"cells={len(y)} stopped={actions[-1]==0}")


if __name__ == "__main__":
    main()
