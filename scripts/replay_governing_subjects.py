"""Read one dependency edge and replay the saved argument chosen at that predicate."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json

from scripts.etym.prepare_event_arguments import RAW
from scripts.train_discourse_twins import digest, save_json
from scripts.train_optical_event_arguments import ARMS, PUBLIC, ROOT, read


def counts(c, old, new, covered):
    c["cases"] += 1
    c["covered"] += covered
    c["original_correct"] += old
    c["correct"] += new
    c["gain"] += new and not old
    c["loss"] += old and not new


def main():
    target = PUBLIC / "governing_subject_replay.json"
    if target.exists():
        raise FileExistsError(target)
    locators = PUBLIC / "source_locators.jsonl.gz"
    prep = read(PUBLIC / "preparation.json")
    if digest(locators) != prep["locators_sha256"]:
        raise ValueError("Changed corpus index")
    with gzip.open(locators, "rt") as stream:
        addresses = {row["source"]: row for row in map(json.loads, stream)}
    protocol = ROOT / "references/governing_subject_replay_protocol.md"
    result = dict(
        protocol=digest(protocol), result=digest(PUBLIC / "result.json"), arms={}
    )
    for arm in ARMS:
        ledger = PUBLIC / (arm + "_events.jsonl.gz")
        if digest(ledger) != read(PUBLIC / (arm + ".json"))["files"][ledger.name]:
            raise ValueError("Changed held predictions")
        pages = defaultdict(dict)
        with gzip.open(ledger, "rt") as stream:
            for row in map(json.loads, stream):
                sid, mark = row["source"].rsplit("#", 1)
                if int(mark) != row["verb"] + 1 or row["verb"] in pages[sid]:
                    raise ValueError("Ambiguous saved predicate")
                pages[sid][row["verb"]] = row
        totals = defaultdict(Counter)
        cases = []
        with ExitStack() as stack:
            files = {}
            for sid, predicates in pages.items():
                interested = [(i, r) for i, r in predicates.items() if r["inherited"]]
                if not interested:
                    continue
                a = addresses[sid]
                filename = a["file"]
                if filename not in files:
                    if digest(RAW / filename) != prep["sources"][filename]["sha256"]:
                        raise ValueError("Changed treebank")
                    files[filename] = stack.enter_context((RAW / filename).open("rb"))
                f = files[filename]
                f.seek(a["offset"])
                block = f.read(a["length"])
                if sha256(block).hexdigest() != a["sha256"]:
                    raise ValueError("Changed source passage")
                words = [
                    v
                    for line in block.decode().splitlines()
                    if len(v := line.split("\t")) == 10 and v[0].isdigit()
                ]
                for i, r in interested:
                    if words[i][7].split(":")[0] != "conj":
                        raise ValueError("Unexpected inherited relation")
                    head = int(words[i][6]) - 1
                    before = max((j for j in predicates if j < i), default=None)
                    gold = [a["gold"] for a in r["roles"]]
                    old = [a["pred"] for a in r["roles"]]
                    entry = dict(
                        source=r["source"],
                        subject_role=int(r["passive"]),
                        gold=gold,
                        old=old,
                    )
                    for name, donor in (("governor", head), ("preceding", before)):
                        available = donor in predicates
                        new = old.copy()
                        if available:
                            previous = predicates[donor]
                            ancestor = previous["roles"][int(previous["passive"])]
                            if (
                                name == "governor"
                                and ancestor["gold"] != gold[int(r["passive"])]
                            ):
                                raise ValueError(
                                    "Annotated governing subject disagrees"
                                )
                            new[int(r["passive"])] = ancestor["pred"]
                        entry[name] = dict(
                            donor=donor, available=available, prediction=new
                        )
                        for part in ("all", r["split"]):
                            counts(
                                totals[part + "/" + name],
                                old == gold,
                                new == gold,
                                available,
                            )
                    cases.append(entry)
        result["arms"][arm] = dict(counts=totals, cases=cases, ledger=digest(ledger))
    ink = result["arms"]["ink"]["counts"]
    total, correct = ink["all/governor"]["cases"], ink["all/governor"]["correct"]
    if total != 262:
        raise ValueError("Wrong inherited-event denominator")
    result["qualifies_for_learning"] = (
        2 * correct >= total and correct >= ink["all/preceding"]["correct"] + 10
    )
    save_json(target, result)
    print(json.dumps({a: result["arms"][a]["counts"] for a in ARMS}, indent=2))


if __name__ == "__main__":
    import os

    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    main()
