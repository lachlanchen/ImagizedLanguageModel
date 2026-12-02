"""Continue a pictured book prefix with the adapted causal ILM, or replay the fixed dictionary panel."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm.dictionary_stream import DictionaryStream, read_strip, strip
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import WEIGHTS
from scripts.etym.word_graph import MODEL, RESULT, ROOT, RUN
from scripts.replay_dictionary_stream import ARCHIVE, unpack
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import Writer, rendered


class BookWriter(Writer):
    def __init__(self):
        self.alphabet = np.load(WEIGHTS / "alphabet.npy", allow_pickle=False)
        self.net = DictionaryStream(len(self.alphabet)).eval()
        self.net.load_state_dict(load_file(str(MODEL / "language.safetensors")))


def replay(model):
    result = RESULT / "free_replay.json"
    if result.exists():
        raise FileExistsError("Free replay completed")
    folder = RUN / "outputs" if RUN else ROOT / "publication/ilm-nature/evidence"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "word_graph_continuations.zip"
    counts = {arm: Counter() for arm in ("parent", "adapted")}
    with ZipFile(ARCHIVE) as source, ZipFile(path, "w", ZIP_DEFLATED) as out:
        records = json.loads(source.read("continuations.json"))
        for j, r in enumerate(records):
            target = unpack(source, r["target"])
            y = model.write(unpack(source, r["prefix"]), len(target))
            for arm, x in [("parent", unpack(source, r["output"])), ("adapted", y)]:
                same = (x == target).all(axis=(1, 2))
                counts[arm].update(
                    cases=1,
                    cells=len(x),
                    exact=int(all(same)),
                    first=int(same[0]),
                    matched=int(same.sum()),
                )
            buf = BytesIO()
            strip(y).save(buf, format="PNG")
            out.writestr(f"{j}/actual.png", buf.getvalue())
            for k in ("prefix", "target"):
                out.writestr(f"{j}/{k}.png", source.read(r[k]))
    write_json(
        result,
        dict(
            scores=counts,
            source=sha(ARCHIVE),
            weights=sha(MODEL / "language.safetensors"),
            archive=sha(path),
        ),
    )
    print(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prefix-png", type=Path)
    group.add_argument("--prefix")
    group.add_argument("--replay", action="store_true")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    model = BookWriter()
    if a.replay:
        replay(model)
        return
    if a.output is None:
        p.error("--output is required for writing")
    cells = read_strip(a.prefix_png) if a.prefix_png else rendered(a.prefix)
    strip(model.write(cells, a.count)).save(a.output)


if __name__ == "__main__":
    main()
