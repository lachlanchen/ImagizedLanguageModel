"""Compare each required spelling with the strongest competing whole word on the same history."""

import json
import math
import os
from pathlib import Path
import signal
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.nice(10)

import numpy as np
import torch
from ilm.visual_lm.grounded_ink import BREAK, BEGIN, load_writer
from ilm.visual_lm.natural_reason import shape
from scripts.fit_grounded_ink_writer import (
    MODEL,
    ROOT,
    FIT,
    digest,
    load_training,
    store,
)


@torch.inference_mode()
def measure(net, row):
    src = row["src"]
    external = {
        w: len(net.bank) + 1 + i
        for i, w in enumerate(dict.fromkeys(w for w in src if w not in net.address))
    }
    ids = dict(net.address)
    ids.update(external)
    src_ids = torch.tensor([[ids[w] for w in src]])
    eye = lambda words: torch.from_numpy(np.stack([shape(w) for w in words]))[None]
    enc = net.encode(eye(src), torch.tensor([row["regions"]]))
    hist_ids, hist_words, missing = [BEGIN], [b""], []
    for group_index, group in enumerate(row["groups"]):
        if group_index:
            hist_ids.append(BREAK)
            hist_words.append(b"")
        for word_index, w in enumerate(group):
            if w not in net.address and w not in external:
                missing.append((len(hist_ids) - 1, group_index, word_index, w))
            hist_ids.append(
                ids.setdefault(w, len(net.bank) + 1 + len(external) + len(hist_ids))
            )
            hist_words.append(w)
    bank, pointer, gate, _, context, _ = net.heads(
        enc, eye(hist_words), torch.tensor([hist_ids]), src_ids
    )
    results = []
    for t, g, n, w in missing:
        cond_log = net.spelling(context[0, t, None], [net.glyph_ids(w)]).double().item()
        gate_log = gate[0, t, 1].double().item()
        whole = torch.nn.functional.pad(bank[0, t].double().exp(), (0, len(external)))
        whole.scatter_add_(0, src_ids[0], pointer[0, t].double().exp())
        best = whole[1:].max().item()
        logp = gate_log + cond_log
        proposed, capped = net.spell_proposals(context[0, t])
        # All of the residual spelling mass is an upper bound for any one rival.
        rival_upper = max(
            best + math.exp(gate_log) * (-math.expm1(cond_log)),
            whole[0].item(),
            gate[0, t, 2].exp().item(),
        )
        results.append(
            dict(
                case=row["id"],
                group=g,
                word=n,
                glyphs=len(w) // 1024,
                spelling_gate=math.exp(gate_log),
                conditional_log=cond_log,
                surface_log=logp,
                best_whole_log=math.log(best),
                loses_to_whole=logp < math.log(best),
                certified_winner=logp > math.log(rival_upper),
                proposed=w in proposed,
                spelling_search_depth_cap=capped,
            )
        )
    return results


def main():
    output = ROOT / "references/evidence/grounded_ink_writer/spelling_use.json"
    if output.exists():
        raise FileExistsError(output)
    signal.alarm(180)
    start = time.monotonic()
    torch.set_num_threads(1)
    rows = [r for r in load_training() if r["witnesses"] is not None]
    fit = json.loads(FIT.read_bytes())
    summary, details = {}, {}
    for arm in ("ordinary", "witnessed"):
        if digest(MODEL / f"{arm}.safetensors") != fit["arms"][arm]["weights"]:
            raise ValueError(f"Final weights differ for {arm}")
        net = load_writer(arm)
        records = [v for r in rows for v in measure(net, r)]
        details[arm] = records
        summary[arm] = dict(
            positions=len(records),
            **{
                k: sum(r[k] for r in records)
                for k in (
                    "loses_to_whole",
                    "certified_winner",
                    "proposed",
                    "spelling_search_depth_cap",
                )
            },
            median_spelling_gate=float(
                np.median([r["spelling_gate"] for r in records])
            ),
            median_conditional_target_log=float(
                np.median([r["conditional_log"] for r in records])
            ),
            median_log_gap_to_whole=float(
                np.median([r["best_whole_log"] - r["surface_log"] for r in records])
            ),
        )
    assert [(r["case"], r["group"], r["word"]) for r in details["ordinary"]] == [
        (r["case"], r["group"], r["word"]) for r in details["witnessed"]
    ]
    protocol = ROOT / "references/grounded_ink_spelling_use_protocol.md"
    store(
        output,
        dict(
            summary=summary,
            records=details,
            dictionary_training_pages=len(rows),
            seconds=time.monotonic() - start,
            fit=digest(FIT),
            protocol=digest(protocol),
            code=digest(Path(__file__)),
            model_code=digest(ROOT / "ilm/visual_lm/grounded_ink.py"),
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
