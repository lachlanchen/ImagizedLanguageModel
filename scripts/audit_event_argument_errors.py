"""Decompose frozen position errors and independently recount their bitmap consequences."""

from collections import Counter, defaultdict
import gzip
import json

from scripts.etym.prepare_event_arguments import samples
from scripts.train_discourse_twins import digest, save_json
from scripts.train_optical_event_arguments import ARMS, PUBLIC, ROLES, SPLITS, read


def main():
    out = PUBLIC / "error_types.json"
    if out.exists():
        raise FileExistsError(out)
    result = read(PUBLIC / "result.json")
    audit = {}
    for arm in ARMS:
        receipt = PUBLIC / (arm + ".json")
        if digest(receipt) != result["arms"][arm]:
            raise ValueError("Changed fit and evaluation receipt")
        ledger = PUBLIC / (arm + "_events.jsonl.gz")
        evidence = read(receipt)
        if digest(ledger) != evidence["files"][ledger.name]:
            raise ValueError("Changed predictions")
        totals = defaultdict(Counter)
        errors = defaultdict(Counter)
        with gzip.open(ledger, "rt") as stream:
            records = map(json.loads, stream)
            for split in SPLITS:
                for sid, words, marked, actor, patient, passive, inherited in samples(
                    split
                ):
                    row = next(records)
                    n = len(words)
                    if (sid, marked, n, passive, inherited, split) != (
                        row["source"],
                        row["verb"],
                        row["n"],
                        row["passive"],
                        row["inherited"],
                        row["split"],
                    ):
                        raise ValueError(
                            "Raw role row lost correspondence with sentence ink"
                        )
                    pair = []
                    for role, record, gold in zip(
                        ROLES, row["roles"], (actor, patient), strict=True
                    ):
                        pred = record["pred"]
                        if record["gold"] != gold or not 0 <= pred <= n:
                            raise ValueError("Changed argument index")
                        same = pred == gold
                        matches_ink = same or (
                            pred < n and gold < n and words[pred] == words[gold]
                        )
                        if matches_ink != record["same_ink"]:
                            raise ValueError(
                                "Recount disagrees with recorded source ink"
                            )
                        pair.append(same)
                        if same:
                            label = (
                                "correct_absent" if gold == n else "correct_expressed"
                            )
                        elif gold == n:
                            label = "supplied_unlabelled_word"
                        elif pred == n:
                            label = "omitted_labelled_word"
                        else:
                            label = (
                                "same_ink_wrong_position"
                                if matches_ink
                                else "different_expressed_word"
                            )
                        errors[split + "/" + role][label] += 1
                    totals[split].update(cases=1, joint=int(all(pair)))
                if totals[split] != {
                    k: evidence["measurements"][split]["all"][v]
                    for k, v in (("cases", "events"), ("joint", "joint"))
                }:
                    raise ValueError("Recount disagrees with recorded primary result")
            if next(records, None) is not None:
                raise ValueError("Trailing ledger rows")
        audit[arm] = dict(inputs=digest(ledger), events=totals, roles=errors)
    save_json(out, dict(primary=digest(PUBLIC / "result.json"), audit=audit))
    print(out)


if __name__ == "__main__":
    import os

    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    main()
