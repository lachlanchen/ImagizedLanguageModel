"""Fit two supervised four-way readers over measured question ink on one CPU core."""
from pathlib import Path
import json
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence
from ilm.visual_lm.dictionary_stream import strip
from ilm.visual_lm.optical_question import OpticalQuestion
from scripts.evidenced_origin_data import questions, NARROW
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered

OUT = ROOT / "references/evidence/optical_question_v1"
MODELS = ROOT / "models/optical_question"
WORK = ROOT / "artifacts/optical_question_v1"


def main():
    if (OUT / "training.json").exists():
        raise FileExistsError("Training receipt already exists")
    (MODELS / "cues").mkdir(parents=True, exist_ok=True)
    for i, group in enumerate(NARROW):
        strip(rendered(group[0])).save(MODELS / "cues" / f"{i}.png")
    torch.set_num_threads(1)
    bank = questions(True)
    rendered_questions = [rendered(s) for group in bank for s in group]
    labels = torch.tensor([i for i, group in enumerate(bank) for _ in group])
    reserved = json.loads((OUT / "questions.json").read_text())
    assert set(sum(bank, [])).isdisjoint(s for lang in reserved.values() for q in lang.values() for s in q)
    receipt = {}
    for mode in ("quarters", "ordered"):
        torch.manual_seed(6203)
        model = OpticalQuestion(mode == "ordered")
        batch_generator = torch.Generator().manual_seed(6214)
        features = [torch.from_numpy(model.features(x)) for x in rendered_questions]
        x = pad_sequence(features, batch_first=True)
        lengths = torch.tensor([len(v) for v in features])
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        start = time.monotonic()
        for step in range(500):
            ids = torch.randint(len(labels), (48,), generator=batch_generator)
            n = lengths[ids]
            logits = model(x[ids, :n.max()], n)
            loss = torch.nn.functional.cross_entropy(logits, labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        path = MODELS / (mode + ".safetensors")
        save_file(model.state_dict(), str(path), metadata={"features":mode})
        receipt[mode] = dict(steps=500, presentations=24000, last_loss=loss.item(),
                             seconds=time.monotonic()-start, parameters=sum(p.numel() for p in model.parameters()),
                             sha256=sha(path))
    write_json(OUT / "training.json", dict(arms=receipt, questions=list(map(len, bank)),
               reserved_sha256=sha(OUT / "questions.json"), writer=sha(ROOT / "models/evidenced_origin/supported_narrow.safetensors")))

if __name__ == "__main__":
    main()
