"""Recount the old-image comparisons from their ledgers and replay the four CLI exhibits."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path("references/evidence")
ESC = ROOT / "shuowen_physical_escape_score"
OPEN = ROOT / "shuowen_open_choice"
PREV = ROOT / "seal_radical_choice"
REUSE = ROOT / "shuowen_physical_transfer"
RECEIPT = ROOT / "shuowen_visual_comparisons.json"
CHECKS = {
    OPEN: "9bc5f85ef4601cc697823a11f76e358aa6f94b360b3e432c3d1e9ed55e6fdf0e",
    PREV: "fbf30c28bb76c268b3adda5f0614434c80555367e1ddb4174dbab9afac8497d8",
    ESC: "de5d59d6e646b7b5c685e2a3d61cd305fa2ba86c997e4a85c1122fa8acd0b549",
    REUSE: "4630a4baaf6e4e5dc67df32295d7b1c8ad3c01fdaad0c066c74657b1e21b2319",
}
NATIVE = "f0150363c1e373e9f57442aac7d10501bccdcbadf57625f21ebd9c521a0a41a9"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verified(folder):
    path = folder / "result.json"
    check(digest(path) == CHECKS[folder], path)
    result = json.loads(path.read_bytes())
    for key, value in result["files"].items():
        check(digest(folder / key) == value, key)
    for key, value in result.get("bindings", {}).items():
        check(digest(Path(key)) == value, key)
    return result


def rows(folder, name="pairs"):
    with gzip.open(folder / (name + ".jsonl.gz")) as reader:
        return list(map(json.loads, reader))


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-12), (a, b))


def intervals(values, seed, mean, ends):
    close(math.fsum(values) / len(values), mean)
    gen = np.random.Generator(np.random.PCG64(seed))
    means = np.concatenate(
        [gen.choice(values, (100, len(values))).mean(axis=1) for _ in range(100)]
    )
    lo, hi = np.quantile(means, [0.025, 0.975])
    close(lo, ends[0])
    close(hi, ends[1])


def match(a, b, c, d):
    delta = math.fsum([b, c, -a, -d])
    return 0.5 if abs(delta) <= 1e-10 else float(delta > 0)


def cli(split, first):
    audits = {}
    for name, case in first.items():
        example = OPEN / "examples" / split / name
        check(
            case == json.loads((example / "assignment.json").read_bytes()),
            "example order",
        )
        cmd = [
            sys.executable,
            "-m",
            "scripts.match_seal_openings",
            example / "seal1.jpg",
            example / "seal2.jpg",
            "--opening",
            example / "opening1.png",
            "--opening",
            example / "opening2.png",
        ]
        reply = json.loads(subprocess.check_output(cmd, timeout=35))
        check(
            (reply["source"], reply["opening"])
            == (case["sources"], case["target_png"]),
            name,
        )
        check(reply["decision"] == case["decision"], name)
        for a, b in zip(np.ravel(reply["bits"]), np.ravel(case["bits"]), strict=True):
            close(a, b)
        close(reply["exchanged_minus_intact_bits"], case["exchanged_minus_intact_bits"])
        audits[name] = reply
    return audits


def assignment(panel, previous, report):
    now = {1.0: "intact", 0.5: "tie", 0.0: "exchanged"}
    diff = []
    first = {}
    counts = Counter()
    for case, old in zip(panel, previous, strict=True):
        check(
            all(
                case[k] == old[k]
                for k in (
                    "ids",
                    "sources",
                    "glosses",
                    "heads",
                    "split",
                    "same_radical",
                    "contains_unseen",
                )
            ),
            case["ids"],
        )
        a, b = case["bits"]
        s = match(*a, *b)
        t = (old["arms"]["radical"]["decision"] + 1) / 2
        check((now[s], now[t]) == (case["decision"], case["original"]), case["ids"])
        check(old["arms"]["prior"]["decision"] == 0, "not a source-independent tie")
        counts[now[t], now[s]] += 1
        diff.append(s - t)
        if s != 0.5:
            first.setdefault("correct" if s == 1 else "incorrect", case)
    for x, v in report["transitions"].items():
        for y, k in v.items():
            check(counts[x, y] == k, (x, y))
    intervals(diff, 20261224, report["gain"], report["interval"])
    check(len(first) == 2, "missing first examples")
    return first


def physical(records, matrices, tables):
    check(len(set(r["group"] for r in records)) == len(records), "repeated family")
    for arm, table in tables.items():
        differences = []
        n = 0
        for rec in sorted(records, key=lambda row: row["group"]):
            item = rec["modes"][arm]
            check(
                item["old_stop"] == item["new_stop"] == "complete"
                and item["old_png"] == item["new_png"]
                and item["identical"],
                "changed reply",
            )
            for old, new, missing, ink in zip(
                item["old_cell"],
                item["new_cell"],
                item["tail"],
                rec["image_bits"],
                strict=True,
            ):
                n += int(missing)
                if missing:
                    close(old, 8202)
                    close(new, 10 + ink)
                else:
                    close(new, old)
            for stage in ("old", "new"):
                close(
                    math.fsum(item[stage + "_cell"]) + item["length_bits"], item[stage]
                )
            differences.append(item["old"] - item["new"])
        check(n == table["uniform_only_cells"], n)
        change = table["gain_per_family"]
        intervals(differences, 20261223, change["mean"], change["limits"])
        for rec in matrices:
            x = rec["modes"][arm]
            check(
                match(*x["old_cost"])
                == x["old"]["credit"]
                == x["new"]["credit"]
                == match(*x["new_cost"]),
                "changed assignment",
            )


def run():
    t = time.monotonic()
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    data = {k: verified(k) for k in CHECKS}
    check(data[ESC]["native_sha256"] == NATIVE, "wrong release")
    receipts = {}
    for split, n, m in (("dev", 339, 40), ("test", 353, 41)):

        def pick(folder, label="pairs"):
            return [r for r in rows(folder, label) if r["split"] == split]

        old = [r for r in pick(PREV) if r["selection"] == "all"]
        check(
            len(old) == n and len(pick(ESC, "rows")) == m and len(pick(ESC)) == 20,
            split,
        )
        exhibits = assignment(pick(OPEN), old, data[OPEN]["splits"][split])
        physical(pick(ESC, "rows"), pick(ESC), data[ESC]["split"][split])
        votes = pick(REUSE, "judgments")
        check(len(votes) == 128 and all(r["transferred"] for r in votes), "review")
        for role, part in data[REUSE]["reviewers"].items():
            for key, result in part[split].items():
                group = [r for r in votes if r["role"] == role and r["arm"] == key]
                check(
                    len(group) == 16
                    and sum(r["stopped_whole"] for r in group) == result["whole"],
                    (role, key),
                )
        receipts[split] = dict(
            earlier_pairs=n,
            families=m,
            choices=20 * 5,
            answers=m * 5,
            ballot_cells=len(votes),
            cli=cli(split, exhibits),
        )
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].strip("/")
    info = dict(
        script=digest(Path(__file__)),
        native=NATIVE,
        pins={str(k): v for k, v in CHECKS.items()},
        comparisons=receipts,
        seconds=time.monotonic() - t,
        resources={
            k: (cg / k).read_text().strip()
            for k in (
                "cpu.max",
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
            )
        },
    )
    RECEIPT.write_text(json.dumps(info, indent=2) + "\n")
    print(digest(RECEIPT))


if __name__ == "__main__":
    run()
