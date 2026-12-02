"""Count reciprocal operation choices by frozen visual readers on Claude's five scope distances."""

from collections import Counter, defaultdict
import json
import torch

from ilm.visual_lm.scope_field import OPERATIONS, load_reader
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.train_scope_field import MODELS, training_rows
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered


def main():
    torch.set_num_threads(1)
    folder = ROOT / "references/evidence/scope_ladder_v1"
    dest = folder / "frozen_writers.json"
    if dest.exists():
        raise FileExistsError(dest)
    panel = folder / "pairs.json"
    assert (
        sha(panel)
        == json.loads((folder / "receipt.json").read_text())["sha256_of_pairs_json"]
    )
    train = {r[0] for r in training_rows()}
    pairs = json.loads(panel.read_text())["pairs"]
    counts, scores = defaultdict(Counter), []
    weights = {}
    for arm in ("local", "persistent"):
        path = MODELS / (arm + ".safetensors")
        reader = load_reader(path)
        weights[arm] = sha(path)
        for row in pairs:
            qs = [q["text"] for q in row["members"]]
            logits = [reader.inspect(rendered(q))[0] for q in qs]
            choices = [OPERATIONS[int(s.argmax())] for s in logits]
            right = [q["wanted"] for q in row["members"]]
            familiar = [q in train for q in qs]
            counts[f'{arm}/{row["language"]}/{row["rung"]}'].update(
                n=1,
                both=int(choices == right),
                changed=int(choices[0] != choices[1]),
                trained_members=sum(familiar),
            )
            scores.append(
                dict(
                    arm=arm,
                    pair=row["pair"],
                    chosen=choices,
                    wanted=right,
                    seen=familiar,
                    logit_gap=float((logits[0] - logits[1]).abs().max()),
                )
            )
    write_json(
        dest, dict(panel=sha(panel), weights=weights, groups=counts, choices=scores)
    )


if __name__ == "__main__":
    main()
