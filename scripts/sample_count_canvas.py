"""Draw a complete definition from a learned reveal law, with a PNG for each step."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ilm import definition_count as native
from ilm import derivative_ink as ink
from ilm.masked_count_definition import Model, MODES
from scripts.write_masked_count_definition import FIT


def sample(model, source, mode, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    session = model.session(source)
    lengths = session.lengths()
    length = int(rng.choice(len(lengths), p=lengths)) + 1
    canvas = [None]*length
    trace = []
    bits = -math.log2(float(lengths[length-1]))
    for _ in range(length):
        j, probabilities = session.select(canvas, mode)
        choice = int(rng.choice(len(probabilities), p=probabilities))
        probability = float(probabilities[choice])
        word = session.surfaces[choice]
        canvas[j] = word
        bits -= math.log2(probability)
        trace.append(dict(position=j,key=word.hex(),probability=probability))
    text = " ".join(native.spelling(word) for word in canvas)
    return dict(text=text, trace=trace, bits=bits, length=length, planned_length=length,
                length_probability=float(lengths[length-1]), stop="length_complete",
                png=ink.answer(text), mode=mode, seed=seed)


def frames(png, trace):
    words = native.target_words(png)
    if len(trace) != len(words) or sorted(r["position"] for r in trace) != list(range(len(words))):
        raise ValueError("Reveal sequence does not cover the final word slots")
    with Image.open(BytesIO(png)) as final:
        final.load()
        current = Image.new(final.mode,final.size,255)
        cursor = 0
        boxes = []
        for word in words:
            right = cursor+len(word)*ink.WIDTH
            boxes.append((cursor,0,right,ink.HEIGHT))
            cursor = right+ink.WIDTH

        def encoded():
            stream = BytesIO()
            current.save(stream, format="PNG")
            return stream.getvalue()

        yield encoded()
        for step,record in enumerate(trace,1):
            j = record["position"]
            if bytes.fromhex(record["key"]) != words[j]:
                raise ValueError("Recorded ink differs from the word at this slot")
            box = boxes[j]
            current.paste(final.crop(box),box)
            if step == len(words):
                if current.tobytes() != final.tobytes():
                    raise ValueError("Last reveal differs from the final output")
                yield png
            else:
                yield encoded()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--mode",choices=MODES,default="infill")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    a = p.parse_args()
    if a.out_dir.exists() and (not a.out_dir.is_dir() or any(a.out_dir.iterdir())):
        p.error("Choose a new or empty output directory")
    source = a.source.read_bytes()
    model = Model.load(FIT)
    result = sample(model,source,a.mode,a.seed)
    png = result.pop("png")
    score = model.score(source,native.target_words(png),a.mode)
    if not math.isclose(score,result["bits"],rel_tol=1e-12):
        raise RuntimeError("Sampled and teacher-clamped paths disagree")
    result.update(source_sha256=sha256(source).hexdigest(),answer_sha256=sha256(png).hexdigest(),
                  fit_sha256=sha256((FIT/"fit.json").read_bytes()).hexdigest(),rescored_bits=score)
    a.out_dir.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.out_dir.parent) as tmp:
        stage = Path(tmp)/"output"
        steps = stage/"steps"
        steps.mkdir(parents=True)
        for i,raw in enumerate(frames(png,result["trace"])):
            (steps/f"{i:02}.png").write_bytes(raw)
        (stage/"answer.png").write_bytes(png)
        (stage/"answer.json").write_text(json.dumps(result,indent=2)+"\n")
        stage.rename(a.out_dir)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
