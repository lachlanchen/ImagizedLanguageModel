"""Restore the first eligible held head and independently render the four slot conditions."""

import gzip
from hashlib import sha256
import json
from types import SimpleNamespace
from zipfile import ZipFile

import torch

from ilm.visual_lm import usage_writer as base
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts.freeze_visual_usage import digest
from scripts.write_visual_usage import ROOT, PageWriter, draw_free

HOME = ROOT / "references/evidence/visual_cue_slot_intervention"
MODEL = ROOT / "models/visual_cue_writer/genuine"
SEAL = "9a0af8baa223b084acb12507bebb4fab32f5ac8ddc7f2c5196d678dcbf69f491"


@torch.inference_mode()
def replay():
    if digest(HOME / "result.json") != SEAL:
        raise ValueError("Changed intervention receipt")
    receipt = json.loads((HOME / "result.json").read_bytes())
    for name, expected in receipt["files"].items():
        if digest(HOME / name) != expected:
            raise ValueError(name)
    for path in (*MODEL.iterdir(),):
        relative = str(path.relative_to(ROOT))
        if relative in receipt["pins"] and digest(path) != receipt["pins"][relative]:
            raise ValueError(relative)
    net, inv = CueWriter.load(MODEL, "cpu")
    writer = PageWriter(net, inv)
    with gzip.open(HOME / "rows.jsonl.gz") as stream:
        rows = [row for line in stream if (row := json.loads(line))["analyzed"]]
    pair = [r for r in rows if r["head_id"] == rows[0]["head_id"]]
    if len(pair) != 2:
        raise ValueError("Expected two eligible usages at the first eligible head")
    compared = []
    with ZipFile(HOME / "pixels.zip") as images:
        for row in pair:
            head, usage = [
                images.read(row[k] + ".png") for k in ("head_png", "usage_png")
            ]
            native = writer.generate(head, usage)
            h, u = writer.register([head, usage])
            src = base.pad([base.source(inv.ids_of(h), inv.ids_of(u))], "cpu")
            memory, padding = base.Writer.encode(net, src)
            cue_logits = net.cue_logits(src)[0].float()
            own, mate = row["selected"]["index"], row["mate_selected"]["index"]
            # Construct weights explicitly. Removing the correct word leaves its
            # conditional distribution over all surviving words.
            weights = torch.zeros((3, len(cue_logits)))
            weights[0, own] = 1
            weights[1, mate] = 1
            surviving = torch.arange(len(cue_logits)) != own
            weights[2, surviving] = (2 * cue_logits[surviving]).softmax(0)
            slots = torch.stack([net.cue_norm(w @ net.cue_values) for w in weights])
            memory = torch.cat((memory.expand(3, -1, -1), slots[:, None]), dim=1)
            padding = torch.nn.functional.pad(
                padding.expand(3, -1), (0, 1), value=False
            )
            decoder = SimpleNamespace(
                surfaces=net.surfaces,
                decode=net.decode,
                encode=lambda _: (memory, padding),
            )
            forced = [
                draw_free(inv, reply)
                for reply in base.Writer.free(decoder, src.expand(3, -1))
            ]
            answers = {}
            for arm, (raw, stop, length) in zip(
                ("native", "own", "mate", "absent"), [native, *forced], strict=True
            ):
                frozen = row["arms"][arm]
                key = sha256(raw).hexdigest()
                if (key, stop, length) != (
                    frozen["png"],
                    frozen["stop"],
                    frozen["length"],
                ) or raw != images.read(key + ".png"):
                    raise ValueError(f"{row['id']} {arm} differed")
                answers[arm] = {"png": key, "stop": stop, "length": length}
            compared.append({"usage": row["id"], "arms": answers})
    return {
        "result_sha256": SEAL,
        "selection": "both usages of first eligible head in release order",
        "replays": compared,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(replay(), indent=2))
