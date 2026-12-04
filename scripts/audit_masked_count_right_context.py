"""Mask the immediate right word at each eligible original canvas decision."""

import argparse
from collections import Counter
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ilm import definition_count as native
from ilm.masked_count_definition import Model
from scripts.etym import affix_definition_data as data
from scripts.fit_masked_count_definition import FIT, OUT as RELEASE
from scripts.sample_count_canvas import frames
from scripts.train_definition_count import bindings, encode

OUT = RELEASE.with_name("masked_count_right_context")
REG = data.ROOT/"references/masked_count_right_context_protocol.md"


def audit(model, source, answer):
    session = model.session(source)
    canvas = [None] * answer["length"]
    events = []
    for step, item in enumerate(answer["trace"]):
        j, p = session.select(canvas,"infill")
        word = session.surfaces[int(np.argmax(p))]
        k = session.index[word]
        if j != item["position"] or word.hex() != item["key"] or float(p[k]) != item["probability"]:
            raise ValueError("Different original decision")
        left = canvas[j-1] if j else None
        right = canvas[j+1] if j+1 < len(canvas) else None
        event = dict(step=step, position=j, word=native.spelling(word), probability=float(p[k]),
                     nonleftmost=any(w is None for w in canvas[:j]), left_edge=j==0,
                     right_edge=j+1==len(canvas), left_seen=left is not None, right_seen=right is not None)
        if right is not None:
            alternative = canvas.copy()
            alternative[j+1] = None
            altered = session.posterior(alternative,j)
            new = session.surfaces[int(np.argmax(altered))]
            event.update(right_word=native.spelling(right), masked_choice=native.spelling(new),
                         changed=new != word, masked_probability_for_original=float(altered[k]),
                         original_minus_masked=float(p[k]-altered[k]))
        events.append(event)
        canvas[j] = word
    return events


def run(freeze_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    seal = data.read(RELEASE/"freeze.json",freeze_sha)
    for name, pin in seal["files"].items():
        data.check(data.sha(RELEASE/name)==pin, "Emission release changed")
    model = Model.load(FIT)
    results, counts, examples = [], {}, {}
    with ZipFile(RELEASE/"pixels.zip") as z:
        def raw(key):
            png=z.read(key+".png")
            data.check(data.digest(png)==key,"Changed image")
            return png

        for row in data.records(RELEASE/"emissions.jsonl.gz", seal["files"]["emissions.jsonl.gz"]):
            split = row["split"]
            bucket = counts.setdefault(split, Counter())
            answer = row["arms"]["infill"]
            src = raw(row["source"])
            events = audit(model,src,answer)
            c = Counter(decisions=len(events), requests=1)
            for attr in ("nonleftmost","left_edge","right_edge","left_seen","right_seen","changed"):
                c[attr] = sum(1 for e in events if e.get(attr))
            c["requests_with_changed_mode"] = int(c["changed"]>0)
            c["different_from_left_writer"] = int(answer["png"]!=row["arms"]["left"]["png"])
            bucket.update(c)
            results.append(dict(split=split, id=row["id"], ordinal=row["ordinal"], source=row["source"],
                                answer=answer["png"], left=row["arms"]["left"]["png"], events=events))
            if split not in examples and c["changed"]:
                i = next(e["step"] for e in events if e.get("changed"))
                stages = list(frames(raw(answer["png"]),answer["trace"]))
                examples[split] = (dict(id=row["id"],ordinal=row["ordinal"],event=events[i],
                                        source=row["source"],answer=answer["png"]),
                                   {"before.png":stages[i],"after.png":stages[i+1],
                                    "source.png":src,"answer.png":raw(answer["png"])})
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        folder = Path(tmp)/"results"
        folder.mkdir()
        records = folder/"events.jsonl.gz"
        records.write_bytes(gzip.compress(b"".join(map(encode,results)),mtime=0))
        specimens = {}
        for split, (info, images) in examples.items():
            directory = folder/split
            directory.mkdir()
            for name,png in images.items():
                (directory/name).write_bytes(png)
            specimens[split] = dict(**info, images={k:data.digest(v) for k,v in images.items()})
        summary = dict(freeze_sha256=freeze_sha, splits=counts, first_change=specimens,
                       events_sha256=data.sha(records), bindings=bindings([Path(__file__).resolve(),REG,
                           FIT/"fit.json", data.ROOT/"scripts/sample_count_canvas.py"]))
        (folder/"result.json").write_bytes(encode(summary))
        folder.rename(OUT)
    print(data.sha(OUT/"result.json"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze_sha256")
    run(parser.parse_args().freeze_sha256)
