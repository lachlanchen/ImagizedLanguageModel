"""Evaluate Claude's retrieval assumptions on frozen states, options and book-backed part vectors."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm.word_graph import GraphReader
from scripts.etym.dictionary_stream import tile
from scripts.etym.word_graph import MODEL, PROMPTS, RESULT, WORK, norm
from scripts.train_dictionary_parts import write_json


def summary(v):
    return (
        dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                np.quantile(v, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            )
        )
        if len(v)
        else {}
    )


def part_span(triples):
    parts = defaultdict(set)
    for r in triples:
        if r["src"] == "graph" and r["rel"] in ("root", "prefix", "suffix", "free"):
            parts[r["split"], norm(r["head"])].add((r["rel"], r["target"]))
    names = sorted(set.union(*parts.values()))

    def vector(values):
        return np.array([float(k in values) for k in names])

    train = np.array([vector(v) for (s, _), v in parts.items() if s == "train"])
    _, singular, directions = np.linalg.svd(train, full_matrices=False)
    basis = directions[singular > 1e-9]
    held = {}
    for (s, w), values in parts.items():
        if s == "development":
            v = vector(values)
            held[w] = bool(np.linalg.norm(v - (v @ basis.T) @ basis) < 1e-8)
    return held, len(basis), len(names)


@torch.inference_mode()
def main():
    dest = RESULT / "proof_conditions.json"
    if dest.exists():
        raise FileExistsError("Proof conditions already measured")
    torch.set_num_threads(2)
    triples = json.loads((WORK / "corpus.json").read_text())["triples"]
    spans, rank, dimension = part_span(triples)
    forms = json.loads((WORK / "forms.json").read_text())
    idx = {t: i for i, t in enumerate(forms)}
    fields = torch.from_numpy(np.load(WORK / "fields.npy"))
    import hashlib

    @lru_cache(None)
    def frame(g):
        return hashlib.sha256(tile(g).tobytes()).digest()

    @lru_cache(None)
    def surface(s):
        if s.startswith("@ink/"):
            return s
        return hashlib.sha256(b"".join(frame(g) for g in s)).digest()

    with gzip.open(WORK / "predictions.jsonl.gz", "rt") as fp:
        saved = [
            r
            for ln in fp
            if (r := json.loads(ln))["arm"] == "linked"
            and (r["mode"] == "bank" or r["form"] == "new")
        ]
    cards = [r for r in saved if r["mode"] == "evidence"]
    panels = [r for r in saved if r["mode"] == "bank"]
    panel_by_target = defaultdict(list)
    for r in panels:
        panel_by_target[surface(r["target"])].append((r["head"], r["rel"]))
    out = {}
    for arm in ("plain", "linked"):
        net = GraphReader().eval()
        net.load_state_dict(load_file(str(MODEL / (arm + ".safetensors"))))
        names = sorted(PROMPTS)
        lookup = {k: i for i, k in enumerate(names)}
        index = torch.tensor([[idx[t] for t in PROMPTS[k]] for k in names])
        vector = net.relation(fields[index]).double().numpy()
        groups = defaultdict(Counter)
        ratios = []
        eps_all = []
        rho_all = []
        ceilings = {k: defaultdict(Counter) for k in ("input", "state")}
        for r in cards:
            ki = [lookup[k] for k, t in r["card"]]
            candidates = vector[ki, 0]
            pair = [lookup[k] for k in r["relations"]]
            sigma = np.linalg.norm(vector[pair[0], 1] - vector[pair[1], 1])
            epsilons = []
            for relation, answer in zip(pair, r["target"]):
                a = ki.index(relation)
                before, after = vector[relation, [1, 3]]
                eps = np.linalg.norm(before - after)
                epsilons.append(eps)
                others = np.delete(candidates, a, axis=0)
                delta = candidates[a] - others
                norm_delta = np.linalg.norm(delta, axis=1)
                rho = min(
                    np.divide(
                        delta @ before,
                        norm_delta,
                        out=np.zeros(len(delta)),
                        where=norm_delta > 0,
                    )
                )
                initial = int((candidates @ before).argmax())
                final = int((candidates @ after).argmax())
                good = surface(r["card"][final][1]) == surface(answer)
                cert = bool(eps < rho)
                if cert and (initial != a or final != a):
                    raise AssertionError("Certified answer flipped")
                eps_all.append(eps)
                rho_all.append(rho)
                metrics = dict(
                    n=1,
                    certified=int(cert),
                    outside_flips=int(not cert and initial != final),
                    correct=int(good),
                )
                for key in ("all", r["source"]):
                    groups[key].update(metrics)
                contents = tuple(
                    (surface(PROMPTS[k][0]), surface(t)) for k, t in r["card"]
                )
                ceilings["input"][
                    surface(r["head"]), surface(PROMPTS[names[relation]][3]), contents
                ][surface(answer)] += 1
                # Row order and the available answer images are also part of the observable.
                ceilings["state"][after.tobytes(), contents][surface(answer)] += 1
            ratios.append(sigma / (2 * max(epsilons)))
        bank_scores = defaultdict(Counter)
        interactions = []
        reply = net.targets(fields)

        @lru_cache(None)
        def q(head, rel):
            return net.query(
                fields[idx[head]][None], fields[idx[PROMPTS[rel][3]]][None]
            )[0]

        for r in panels:
            head, rel, t = r["head"], r["rel"], r["target"]
            answers = r["options"]
            query = q(head, rel)
            winner = int((reply[[idx[v] for v in answers]] @ query).argmax())
            right = surface(answers[winner]) == surface(t)
            witness = next(
                (
                    (x, k)
                    for x, k in panel_by_target[surface(t)]
                    if norm(x) != norm(head) and k != rel
                ),
                None,
            )
            categories = ["crossed" if witness else "uncrossed"]
            if r["source"] == "graph" and norm(head) in spans:
                categories.append("in_span" if spans[norm(head)] else "off_span")
            if witness:
                x, k = witness
                contrast = (q(head, rel) - q(head, k)) - (q(x, rel) - q(x, k))
                interactions.append(float(contrast @ reply[idx[t]]))
            for key in categories:
                bank_scores[key].update(
                    n=1, correct=int(right), chance=1 / len(answers)
                )
        out[arm] = dict(
            cards=dict(groups),
            epsilon=summary(eps_all),
            rho=summary(rho_all),
            sigma_over_twice_max_epsilon=summary(ratios),
            ceilings={
                k: sum(max(c.values()) for c in classes.values())
                for k, classes in ceilings.items()
            },
            bank=dict(bank_scores),
            signed_crossed_interaction=summary(interactions),
        )
    write_json(
        dest,
        dict(
            arms=out,
            part_dimensions=dimension,
            training_rank=rank,
            held_part_subjects=len(spans),
        ),
    )
    print(json.dumps(out["linked"], indent=1))


if __name__ == "__main__":
    main()
