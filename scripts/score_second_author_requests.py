"""Score the predeclared Claude development questions on the frozen visual request encoders."""

from collections import Counter, defaultdict
import json
import torch
from scripts.etym.word_graph import ROOT
from scripts.etym.dictionary_parts import sha
from scripts.evaluate_lexical_request import predictors
from scripts.lexical_request_data import NAMES, RESULT
from scripts.train_dictionary_parts import write_json


def main():
    dest = RESULT / "claude_development.json"
    if dest.exists():
        raise FileExistsError("Development assessment completed")
    src = ROOT / "references/evidence/word_graph_requests_v1"
    assert (
        sha(src / "requests.json")
        == json.loads((src / "receipt.json").read_text())["sha256_of_requests_json"]
    )
    rows = [
        r
        for r in json.loads((src / "requests.json").read_text())["requests"]
        if r["split"] == "development"
    ]
    torch.set_num_threads(2)
    scores = predictors([r["text"] for r in rows])
    outcomes = {}
    for arm, logits in scores.items():
        metrics = defaultdict(Counter)
        sets = defaultdict(list)
        records = []
        for i, r in enumerate(rows):
            if r["part"] == "held":
                prediction = NAMES[int(logits[i].argmax())]
                metrics["single"].update(n=1, correct=int(prediction == r["relation"]))
                records.append(
                    dict(text=r["text"], target=r["relation"], prediction=prediction)
                )
            elif r["part"] == "matched":
                sets[r["set"]].append(i)
        for label, ids in sets.items():
            choices = sorted({r["relation"] for r in (rows[i] for i in ids)})
            predictions = [
                choices[int(logits[i, [NAMES.index(n) for n in choices]].argmax())]
                for i in ids
            ]
            ok = all(p == rows[i]["relation"] for p, i in zip(predictions, ids))
            tier = rows[ids[0]]["tier"]
            metrics[tier].update(n=1, correct=int(ok))
            records.append(
                dict(
                    set=label,
                    target=[rows[i]["relation"] for i in ids],
                    prediction=predictions,
                )
            )
        outcomes[arm] = dict(metrics=dict(metrics), records=records)
        print(arm, dict(metrics))
    write_json(
        dest,
        dict(source=sha(src / "requests.json"), split="development", results=outcomes),
    )


if __name__ == "__main__":
    main()
