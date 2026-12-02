"""Measure visual spelling overlap and remove the train-membership cue in lexical choice panels."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import json
import numpy as np
import torch

from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.etym.word_graph import RESULT, PROMPTS, SEED, WORK, norm
from scripts.train_dictionary_parts import write_json
from scripts.write_word_graph import GraphWriter


@torch.inference_mode()
def main():
    if (RESULT / "panel_audit.json").exists():
        raise FileExistsError("Candidate diagnostic already completed")
    torch.set_num_threads(2)
    forms = json.loads((WORK / "forms.json").read_text())
    ids = {s: i for i, s in enumerate(forms)}
    fields = torch.from_numpy(np.load(WORK / "fields.npy"))
    graph = GraphWriter().graph
    answers = graph.targets(fields)
    triples = json.loads((WORK / "corpus.json").read_text())["triples"]
    with np.load(WORK / "historic.npz") as z:
        shapes = dict(zip(z["keys"], z["ink"]))
    import hashlib

    @lru_cache(None)
    def sign(c):
        raw = shapes[c] if c in shapes else tile(c)
        return hashlib.sha256(raw.tobytes()).digest()

    @lru_cache(None)
    def cells(s):
        return (sign(s),) if s.startswith("@ink/") else tuple(sign(c) for c in s)

    @lru_cache(maxsize=150000)
    def spelling(a, b):
        s, t = cells(a), cells(b)
        return SequenceMatcher(
            None, s, t, autojunk=False
        ).find_longest_match().size / len(t)

    levels = defaultdict(Counter)
    valid = defaultdict(set)
    for r in triples:
        k = r["rel"]
        t = cells(r["target"])
        valid[norm(r["head"]), k].add(t)
        if r["split"] == "train":
            levels[k][t] += 1
    pools = defaultdict(dict)
    for r in triples:
        if r["split"] == "development":
            k = r["rel"]
            t = cells(r["target"])
            pools[k, t in levels[k]].setdefault(t, r["target"])
    pools = {k: list(d.values()) for k, d in pools.items()}
    rng = np.random.default_rng(SEED)
    stats = defaultdict(Counter)
    missing = Counter()
    with gzip.open(WORK / "predictions.jsonl.gz", "rt") as f, gzip.open(
        WORK / "panel_audit.jsonl.gz", "wt"
    ) as out:
        for line in f:
            r = json.loads(line)
            if r["mode"] != "bank" or r["arm"] != "linked":
                continue
            k = r["rel"]
            head = r["head"]
            target = r["target"]
            known = r["seen"]
            group = [
                r["source"],
                r["source"] + "/" + k,
                "all",
                ("seen" if known else "unseen"),
            ]
            query = graph.query(
                fields[ids[head]][None], fields[ids[PROMPTS[k][3]]][None]
            )
            pool = pools[k, known]
            options = []
            for j in rng.permutation(len(pool)):
                b = pool[j]
                if cells(b) not in valid[norm(head), k]:
                    options.append(b)
                if len(options) == 31:
                    break
            if options:
                options.append(target)
                rng.shuffle(options)
            else:
                for g in group:
                    missing[g] += 1
            for setting, choices in [("original", r["options"]), ("matched", options)]:
                if not choices:
                    continue
                if setting == "matched":
                    assert all((cells(t) in levels[k]) == known for t in choices)
                ix = choices.index(target)
                values = (query @ answers[[ids[t] for t in choices]].T)[0].numpy()
                spell = [spelling(head, t) for t in choices]
                freq = [levels[k][cells(t)] for t in choices]
                top = int(np.argmax(values))
                if setting == "original" and top != choices.index(r["pred"]):
                    raise ValueError("Frozen model choice failed CPU replay")
                metrics = dict(
                    n=1,
                    correct=int(top == ix),
                    spell=int(np.argmax(spell) == ix),
                    frequency=int(np.argmax(freq) == ix),
                    size=len(choices),
                    chance=1 / len(choices),
                )
                for g in group:
                    stats[setting + "/" + g].update(metrics)
                if setting == "matched":
                    out.write(
                        json.dumps(
                            dict(
                                head=head,
                                source=r["source"],
                                relation=k,
                                answer=ix,
                                options=choices,
                                model=top,
                                spelling=int(np.argmax(spell)),
                            )
                        )
                        + "\n"
                    )
    write_json(
        RESULT / "panel_audit.json",
        dict(
            groups=dict(stats),
            missing=dict(missing),
            records=sha(WORK / "panel_audit.jsonl.gz"),
        ),
    )
    for key in (
        "original/all",
        "matched/all",
        "original/graph/root",
        "matched/graph/root",
        "original/graph/prefix",
        "matched/graph/prefix",
    ):
        print(key, stats[key])


if __name__ == "__main__":
    main()
