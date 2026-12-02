"""Score visible-evidence switches and fixed same-relation candidate panels separately."""

from collections import Counter, defaultdict
from functools import lru_cache
import itertools
import json

import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm.word_graph import GraphReader
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.etym.word_graph import MODEL, PROMPTS, RESULT, SEED, WORK, norm
from scripts.train_dictionary_parts import write_json


@torch.inference_mode()
def evaluate():
    dest = RESULT / "scores.json"
    if dest.exists():
        raise FileExistsError("Evaluation completed")
    torch.set_num_threads(2)
    data = json.loads((WORK / "corpus.json").read_text())["triples"]
    texts = json.loads((WORK / "forms.json").read_text())
    fields = torch.from_numpy(np.load(WORK / "fields.npy"))
    ids = {s: i for i, s in enumerate(texts)}
    with np.load(WORK / "historic.npz") as z:
        historical = dict(zip(z["keys"], z["ink"]))

    @lru_cache(None)
    def physical(t):
        return hbytes(
            historical[t].tobytes()
            if t.startswith("@ink/")
            else b"".join(tile(c).tobytes() for c in t)
        )

    def hbytes(blob):
        import hashlib

        return hashlib.sha256(blob).hexdigest()

    names = sorted(PROMPTS)
    relid = {n: i for i, n in enumerate(names)}
    prompts = torch.tensor([[ids[t] for t in PROMPTS[n]] for n in names])
    levels = defaultdict(Counter)
    attested = defaultdict(set)
    cards = defaultdict(lambda: defaultdict(set))
    for r in data:
        src, w, k, t = [r[a] for a in ("src", "head", "rel", "target")]
        attested[norm(w), k].add(physical(t))
        if r["split"] == "train":
            levels[k][t] += 1
        else:
            cards[src, w][k].add(t)
    train_banks = {}
    for k, counts in levels.items():
        unique = {}
        for t, n in counts.items():
            digest = physical(t)
            if digest not in unique:
                unique[digest] = [t, 0]
            unique[digest][1] += n
        train_banks[k] = unique
    rng = np.random.default_rng(SEED)
    arrays = {k: list(v) for k, v in train_banks.items()}
    panels = []
    for r in data:
        if r["split"] == "train":
            continue
        w, k, t = r["head"], r["rel"], r["target"]
        bank = train_banks.get(k, {})
        invalid = attested[norm(w), k]
        others = []
        # Deterministic shuffling, including the answer, removes any positional cue.
        for j in rng.permutation(len(bank)):
            d = arrays[k][j]
            if d not in invalid:
                others.append(bank[d][0])
            if len(others) == 31:
                break
        if not others:
            continue
        options = others + [t]
        rng.shuffle(options)
        panels.append((r, options, options.index(t), physical(t) in bank))
    card_cases = []
    for (src, w), relations in sorted(cards.items()):
        fields1 = sorted(
            (k, next(iter(vals))) for k, vals in relations.items() if len(vals) == 1
        )
        rng.shuffle(fields1)
        paired = next(
            (
                (i, j)
                for i, j in itertools.combinations(range(len(fields1)), 2)
                if physical(fields1[i][1]) != physical(fields1[j][1])
            ),
            None,
        )
        if paired:
            card_cases.append((src, w, fields1, paired))
    logs = []
    summary = {}
    for arm in ("plain", "linked"):
        net = GraphReader().eval()
        net.load_state_dict(load_file(str(MODEL / (arm + ".safetensors"))))
        reply = net.targets(fields)
        qfields = fields[prompts]
        scores = (net.relation(qfields) @ net.relation(qfields[:, 0]).T).numpy()
        vis = defaultdict(Counter)
        ranked = defaultdict(Counter)

        def counter(keys, metrics, book):
            for key in keys:
                book[key].update(metrics)

        for src, w, card, pair in card_cases:
            choices = np.array([relid[k] for k, _ in card])
            true = [card[i][1] for i in pair]
            for form_id, form in ((1, "familiar"), (3, "new")):
                predicted = [
                    card[int(scores[choices[i], form_id, choices].argmax())][1]
                    for i in pair
                ]
                correct = [physical(a) == physical(b) for a, b in zip(predicted, true)]
                counter(
                    ["all/" + form, src + "/" + form],
                    dict(
                        n=1,
                        both=int(all(correct)),
                        each=sum(correct),
                        same=int(physical(predicted[0]) == physical(predicted[1])),
                        chance=1 / (len(card) ** 2),
                    ),
                    vis,
                )
                logs.append(
                    dict(
                        arm=arm,
                        mode="evidence",
                        head=w,
                        source=src,
                        form=form,
                        relations=[card[i][0] for i in pair],
                        target=true,
                        pred=predicted,
                        card=card,
                    )
                )
        for r, options, idx, seen in panels:
            w, k, t = r["head"], r["rel"], r["target"]
            q = qfields[relid[k], 3][None]
            selected = reply[[ids[v] for v in options]]
            values = (net.query(fields[ids[w]][None], q) @ selected.T)[0].numpy()
            rank = int(np.where(np.argsort(-values, kind="stable") == idx)[0][0]) + 1
            freq = [
                train_banks.get(k, {}).get(physical(v), ("", 0))[1] for v in options
            ]
            metrics = dict(
                n=1,
                top1=int(rank == 1),
                rr=1 / rank,
                chance=1 / len(options),
                size=len(options),
                freq=int(np.argmax(freq) == idx),
            )
            counter(
                ["all", r["src"], r["src"] + "/" + k, "seen" if seen else "unseen"],
                metrics,
                ranked,
            )
            logs.append(
                dict(
                    arm=arm,
                    mode="bank",
                    head=w,
                    source=r["src"],
                    rel=k,
                    target=t,
                    pred=options[int(np.argmax(values))],
                    rank=rank,
                    options=options,
                    seen=seen,
                )
            )
        summary[arm] = dict(visible=dict(vis), ranked=dict(ranked))
    s = [summary[a]["visible"]["all/new"] for a in ("plain", "linked")]
    result = dict(
        arms=summary,
        transfer_pass=(s[1]["both"] / s[1]["n"] - s[0]["both"] / s[0]["n"] >= 0.10),
        scored_triples=len(panels),
        eligible_cards=len(card_cases),
    )
    # Predictions and panel membership remain in the private working area.
    import gzip

    with gzip.open(WORK / "predictions.jsonl.gz", "wt") as f:
        for row in logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    result["predictions"] = sha(WORK / "predictions.jsonl.gz")
    write_json(dest, result)
    print("Card gain rule", result["transfer_pass"])
    for a in summary:
        print(a, summary[a]["visible"]["all/new"], summary[a]["ranked"]["all"])


if __name__ == "__main__":
    evaluate()
