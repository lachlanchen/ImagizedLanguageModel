"""Read saved replies and independently compare their image bytes against the source evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from ilm.visual_lm.dictionary_stream import strip, read_strip
from scripts.etym.dictionary_parts import sha
from scripts.etym.word_graph import WORK as GRAPH, PROMPTS
from scripts.evaluate_scope_field import pages, request_pairs, ink
from scripts.lexical_request_data import card_rows
from scripts.train_dictionary_parts import write_json
from scripts.train_scope_field import WORK, OUT, MODELS
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_scope_field import ScopeWriter


def image_cells(blob):
    with Image.open(BytesIO(blob)) as image:
        pixels = 255 - np.asarray(image.convert("L"))
    return pixels.reshape(32, -1, 32).transpose(1, 0, 2).copy()


def digest(x):
    return sha256(x.tobytes()).digest()


def main():
    if (OUT / "audit.json").exists():
        raise FileExistsError("Saved output audit exists")
    result = json.loads((OUT / "result.json").read_text())
    refs = {}
    for dom, _, head, version, _, _, targets in pages():
        refs[dom, head, version] = {
            k: {digest(y) for y in ys} for k, ys in targets.items()
        }
    assert (
        sha(WORK / "emissions.zip") == result["archive"]
        and sha(WORK / "answers.jsonl.gz") == result["replies"]
    )
    pairs = {r["id"]: r for r in request_pairs()}
    runs = defaultdict(dict)
    n = 0
    with ZipFile(WORK / "emissions.zip") as z, gzip.open(
        WORK / "answers.jsonl.gz", "rt"
    ) as log:
        bitmap = {p: digest(image_cells(z.read(p))) for p in z.namelist()}
        for line in log:
            rec = json.loads(line)
            group = pairs[rec["pair"]]
            winners = []
            for r in rec["reads"]:
                actual = bitmap.get(r["member"])
                match = (
                    actual
                    in refs[rec["domain"], rec["head"], rec["version"]][r["target"]]
                )
                assert match == r["hit"]
                winners.append(match)
                n += 1
            key = f"{rec['arm']}/{group['group']}/{group['lang']}/{rec['domain']}"
            runs[key, rec["head"], rec["pair"]][rec["version"]] = all(winners)
    tally = defaultdict(Counter)
    for (k, _, _), vers in runs.items():
        assert set(vers) == {"real", "edit"}
        tally[k].update(hit=int(all(vers.values())), n=1)
    assert tally == result["scores"]
    # Supplemental user example; 言 is a training-family entry for the older
    # historical writer. It has no bearing on the held evaluation.
    torch.set_num_threads(1)
    stages = ("oracle", "bronze", "seal")
    net = ScopeWriter()
    vals = card_rows("train")["hanziyuan", "言"]
    with np.load(GRAPH / "historic.npz") as f:
        historic = dict(zip(f["keys"], f["ink"], strict=True))
    dest = MODELS / "examples" / "yan"
    dest.mkdir(parents=True, exist_ok=True)
    order = ("seal", "oracle", "bronze")
    pack_page(
        ink("言"),
        [ink(PROMPTS[k][0]) for k in order],
        [historic[vals[k]][None] for k in order],
    ).save(dest / "page.png")
    pg = read_page(dest / "page.png")
    outcomes = []
    for i, q in enumerate(
        (
            "請給我甲骨文。",
            "請給我金文。",
            "請給我小篆。",
            "請說明「言」的演變，並依次展示甲骨文、金文和小篆。",
        )
    ):
        strip(ink(q)).save(dest / f"question-{i}.png")
        y, stop = net.answer(pg, read_strip(dest / f"question-{i}.png"))
        if len(y):
            strip(y).save(dest / f"answer-{i}.png")
        forms = [
            k for k in stages if any(np.array_equal(c, historic[vals[k]]) for c in y)
        ]
        outcomes.append(
            dict(
                question=q,
                emitted=len(y),
                stopped=stop,
                source_shapes=forms,
                sha256=digest(y).hex(),
            )
        )
    write_json(
        OUT / "audit.json",
        dict(
            readings=n,
            unique_images=len(bitmap),
            matched_groups=len(tally),
            yan=outcomes,
        ),
    )


if __name__ == "__main__":
    main()
