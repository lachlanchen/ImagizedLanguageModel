"""Write a translation strip directly from a Chinese PNG on CPU."""

import argparse
import json
from pathlib import Path

import torch

from ilm.visual_lm.translation_memory import TranslationMemory, hybrid
from scripts.write_visual_usage import native, ROOT

MODEL = ROOT / "models/visual_translation_writer"
BANK = MODEL / "memory"


@torch.inference_mode()
def answer(runtime, bank, source, mode):
    if mode == "lexical":
        row_id, index, score = bank.lexical(native(source)[0])
        keys = bank.targets[index]
        return (
            runtime.render(keys),
            "copied_end",
            len(keys),
            {"row_id": row_id, "score": score},
        )
    return answer_conditioned(runtime, bank, runtime.condition(source), mode)


def answer_conditioned(runtime, bank, state, mode):
    if mode == "free":
        return (*runtime.free(state), {})
    if mode == "nearest":
        ids, _, scores = bank.neighbours(state.vector)
        keys = bank.targets[ids[0]]
        return (
            runtime.render(keys),
            "copied_end",
            len(keys),
            {"row_id": bank.target_ids[ids[0]], "score": scores[0]},
        )
    if mode == "hybrid":
        keys, stop, info = hybrid(runtime, state, bank)
        return runtime.render(keys), stop, len(keys), info
    raise ValueError(mode)


if __name__ == "__main__":
    from ilm.visual_lm.translation_writer import Translator

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--model", type=Path, default=MODEL / "genuine")
    p.add_argument("--memory", type=Path, default=BANK)
    p.add_argument(
        "--mode", choices=("free", "hybrid", "nearest", "lexical"), default="hybrid"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    rt = Translator.load(a.model)
    mem = None if a.mode == "free" else TranslationMemory.load(a.memory)
    raw, stop, length, trace = answer(rt, mem, a.source.read_bytes(), a.mode)
    a.output.write_bytes(raw)
    if a.trace:
        a.trace.write_text(
            json.dumps(
                dict(mode=a.mode, stop=stop, length=length, **trace),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    print(stop, length)
