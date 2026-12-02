"""Fit five scalars on omitted training wordings and score the fixed evidence cards."""

from collections import Counter, defaultdict
import gzip
import json
import time
import numpy as np
import torch
from torch.nn import functional as F

from ilm.visual_lm.glyph_request_memory import RequestMemory
from scripts.etym.word_graph import MODEL, PROMPTS, RESULT, ROOT, SEED, WORK
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import rendered
from scripts.write_word_graph import GraphWriter


def get_bank():
    return RequestMemory(
        [[rendered(t) for t in PROMPTS[k][:3]] for k in sorted(PROMPTS)]
    )


@torch.inference_mode()
def neural_scores(writer, questions, keys):
    q = torch.cat([writer.encode(rendered(t)) for t in questions])
    return writer.graph.relation(q) @ writer.graph.relation(keys).T


def train(memory, writer, keys, names):
    start = time.monotonic()
    text = [s for k in names for s in PROMPTS[k][:3]]
    n = len(text)
    labels = torch.arange(len(names)).repeat_interleave(3)
    omitted = torch.zeros(n, len(names), 3, dtype=torch.bool)
    omitted[torch.arange(n), labels, torch.arange(n) % 3] = True
    scores = torch.from_numpy(np.stack([memory.scores(rendered(s)) for s in text]))
    neural = neural_scores(writer, text, keys).clone()
    coefs = torch.nn.Parameter(torch.zeros(5))
    opt = torch.optim.Adam([coefs], lr=0.03)
    for _ in range(400):
        optical = (
            (scores @ coefs[:4].softmax(0)).masked_fill(omitted, -torch.inf).amax(-1)
        )
        mix = coefs[4].sigmoid()
        loss = F.cross_entropy(14 * (mix * optical + (1 - mix) * neural), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    elapsed = time.monotonic() - start
    if elapsed > 300:
        raise RuntimeError("Fitting exceeded the registered time ceiling")
    return dict(
        orders=coefs[:4].softmax(0).detach().tolist(),
        memory_fraction=float(coefs[4].detach().sigmoid()),
        steps=400,
        seconds=elapsed,
    )


def main():
    if (RESULT / "memory.json").exists():
        raise FileExistsError("Reserved query trial already completed")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    writer = GraphWriter()
    memory = get_bank()
    names = sorted(PROMPTS)
    idx = {k: i for i, k in enumerate(names)}
    with torch.inference_mode():
        keys = torch.cat([writer.encode(rendered(PROMPTS[k][0])) for k in names])
    learned = train(memory, writer, keys, names)
    write_json(MODEL / "question_memory.json", learned)
    fresh = json.loads(
        (ROOT / "references/evidence/word_graph_v1/fresh_questions.json").read_text()
    )
    totals = defaultdict(Counter)
    with gzip.open(WORK / "predictions.jsonl.gz", "rt") as fp:
        cards = [
            r
            for line in fp
            if (r := json.loads(line))["arm"] == "linked"
            and r["mode"] == "evidence"
            and r["form"] == "new"
        ]
    with gzip.open(WORK / "request_memory_predictions.jsonl.gz", "wt") as fp:
        for form, text in [
            ("familiar", [PROMPTS[k][1] for k in names]),
            ("previous", [PROMPTS[k][3] for k in names]),
            *[(f"fresh{j+1}", [fresh[k][j] for k in names]) for j in range(2)],
        ]:
            neural = neural_scores(writer, text, keys).numpy()
            optical = np.stack([memory.scores(rendered(t)) for t in text])
            mix = learned["memory_fraction"]
            combo = (
                mix * (optical @ np.array(learned["orders"])).max(axis=2)
                + (1 - mix) * neural
            )
            for arm, scores in [
                ("linked", neural),
                ("equal", optical.mean(axis=3).max(axis=2)),
                ("combined", combo),
            ]:
                for r in cards:
                    options = [idx[k] for k, t in r["card"]]
                    positions = [
                        int(scores[idx[k], options].argmax()) for k in r["relations"]
                    ]
                    answers = [r["card"][i][1] for i in positions]
                    good = [
                        a == b
                        or (
                            not a.startswith("@ink/")
                            and not b.startswith("@ink/")
                            and np.array_equal(rendered(a), rendered(b))
                        )
                        for a, b in zip(answers, r["target"])
                    ]
                    for source in ("all", r["source"]):
                        totals[f"{form}/{arm}/{source}"].update(
                            n=1, both=int(all(good)), each=sum(good)
                        )
                    fp.write(
                        json.dumps(
                            dict(
                                head=r["head"],
                                source=r["source"],
                                form=form,
                                arm=arm,
                                choices=positions,
                                correct=good,
                            )
                        )
                        + "\n"
                    )
    totals = dict(totals)

    def difference(form):
        a, b = [totals[f"{form}/{arm}/all"] for arm in ("combined", "linked")]
        return (a["both"] - b["both"]) / a["n"]

    passed = (
        all(difference(f) >= 0.1 for f in ("fresh1", "fresh2"))
        and difference("familiar") >= -0.01
    )
    write_json(
        RESULT / "memory.json", dict(weights=learned, groups=totals, passed=passed)
    )
    for k, v in totals.items():
        if k.endswith("/all"):
            print(k, v["both"], v["n"], flush=True)


if __name__ == "__main__":
    main()
