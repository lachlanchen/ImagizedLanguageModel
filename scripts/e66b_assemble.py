"""E66b, last step: the registered reading of the two runs (protocol: references/training_beside_the_mixer_like_text_protocol.md).

  python3 scripts/e66b_assemble.py --runs runs/e66b_A --setting A
  python3 scripts/e66b_assemble.py --runs runs/e66b_B --setting B

--runs holds data/ (manifest.json, memory.json, memory.npz), plain/ and beside/ as written by
scripts/gpu/prepare_like_text.py and scripts/gpu/train_beside_like_text.py. Every score is recomputed from the saved
probabilities of each token and compared with the logged one. Checkpoints are chosen on the development tokens;
differences are taken token by token on the test tokens with 95% intervals over blocks of 512 tokens. Writes
references/evidence/e66b_like_text/setting_<A|B>.json and refuses to overwrite it.

The registered reading uses every development and test token. Two additions asked for by the workstation, which
change no registered number: `--drop-dev-tail N --drop-test-head M` adds the same reading without the tokens of a
document that lies across the cut between the two intervals (setting A: 36 and 38), under `without_shared_document`;
and every time to a quality is given with and without the seconds of the memory's pass, which the joined arms pay
once and the plain network does not. A quality not reached inside the budget is reported as not reached, with the
budget, and is never replaced by a number.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fit_share(pm, pn):
    w = 0.5
    for _ in range(60):
        w = float(np.mean(w * pm / (w * pm + (1 - w) * pn)))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--setting", choices=("A", "B"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--times", default="900,1800", help="the two registered moments in seconds (other values only for a smoke test)")
    ap.add_argument("--drop-dev-tail", type=int, default=0, help="sensitivity: leave out the last N development tokens (a document shared with the test interval)")
    ap.add_argument("--drop-test-head", type=int, default=0, help="sensitivity: leave out the first N test tokens (the same document)")
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out) if a.out else ROOT / f"references/evidence/e66b_like_text/setting_{a.setting}.json"
    if out.exists():
        sys.exit(f"{out} exists: this setting is assembled")
    man = json.loads((runs / "data/manifest.json").read_text())
    memory = json.loads((runs / "data/memory.json").read_text())
    if man["setting"] != a.setting:
        sys.exit(f"the data folder holds setting {man['setting']}")
    early, late = (float(x) for x in a.times.split(","))
    mem = np.load(runs / "data/memory.npz")
    pm = {k: np.maximum(mem[k].astype(np.float64)[1:], 1e-12) for k in ("dev_frozen", "test_frozen", "dev_learning", "test_learning")}
    per = {k: man[f"{k}_tokens"] / man[f"{k}_characters"] for k in ("dev", "test")}
    bits = lambda p: -np.log2(p)

    def curve(arm):
        rows = []
        for line in (runs / arm / "log.jsonl").read_text().splitlines():
            rec = json.loads(line)
            z = np.load(runs / arm / "evals" / f"step_{rec['step']:08d}.npz")
            pn = {k: np.maximum(z[k].astype(np.float64), 1e-12) for k in ("dev", "test")}
            w = fit_share(pm["dev_frozen"], pn["dev"])
            row = dict(step=rec["step"], seconds=rec["trained_seconds"], share=w,
                       token_bits=dict(network=bits(pn["test"]), joined=bits(w * pm["test_frozen"] + (1 - w) * pn["test"])))
            for k in ("dev", "test"):
                row[k] = dict(network=float(bits(pn[k]).mean() * per[k]), joined=float(bits(w * pm[f"{k}_frozen"] + (1 - w) * pn[k]).mean() * per[k]),
                              joined_learning=rec["bits_per_character"][k]["joined_learning"])
                logged = rec["bits_per_character"][k]
                if abs(logged["network"] - row[k]["network"]) > 2e-4 or abs(logged["joined_frozen"] - row[k]["joined"]) > 2e-4:  # the arrays are saved in single precision
                    sys.exit(f"{arm} step {rec['step']}: the saved probabilities do not give the logged score on {k}")
            rows.append(row)
        return rows

    plain, beside = curve("plain"), curve("beside")
    best = lambda rows, what: min(rows, key=lambda r: r["dev"][what])
    chosen = dict(plain=best(plain, "network"), plain_joined=best(plain, "joined"), beside=best(beside, "joined"))
    token = dict(plain=chosen["plain"]["token_bits"]["network"], plain_joined=chosen["plain_joined"]["token_bits"]["joined"],
                 beside=chosen["beside"]["token_bits"]["joined"], memory=bits(pm["test_frozen"]))
    test = {k: float(v.mean() * per["test"]) for k, v in token.items()}

    def difference(x, y):
        d = (token[x] - token[y]) * per["test"]
        blocks = np.array([d[i : i + 512].mean() for i in range(0, len(d), 512)])
        half = 1.96 * blocks.std(ddof=1) / np.sqrt(len(blocks))
        return dict(mean=float(d.mean()), low=float(blocks.mean() - half), high=float(blocks.mean() + half), blocks=len(blocks))

    def first_reaching(rows, what, quality):
        for r in rows:
            if r["test"][what] <= quality:
                return r["seconds"]
        return None

    at = lambda rows, moment: next((r for r in rows if r["seconds"] >= moment), rows[-1])
    d_memory_plain = difference("memory", "plain")
    d_plain_joined = difference("plain", "plain_joined")
    d_joined_beside = difference("plain_joined", "beside")
    reach_early = first_reaching(plain, "joined", at(beside, early)["test"]["joined"])
    reach_late = first_reaching(plain, "joined", at(beside, late)["test"]["joined"])
    if a.setting == "A":
        predictions = {
            "1 the plain network is at least 0.15 below the frozen memory": d_memory_plain["mean"] >= 0.15,
            "2 joined afterwards is at least 0.03 below the plain network, interval excluding zero": d_plain_joined["mean"] >= 0.03 and d_plain_joined["low"] > 0,
            "3 trained beside and joined afterwards differ by less than 0.02": abs(d_joined_beside["mean"]) < 0.02,
            f"4 joined afterwards reaches the quality of the arm trained beside at {early:.0f} s within {late:.0f} s": reach_early is not None and reach_early <= late,
        }
    else:
        predictions = {
            "5 the plain network is at least 0.3 below the frozen memory": d_memory_plain["mean"] >= 0.3,
            "6 joined afterwards is at least 0.05 below the plain network, interval excluding zero": d_plain_joined["mean"] >= 0.05 and d_plain_joined["low"] > 0,
            "7 trained beside is at least 0.01 below joined afterwards, interval excluding zero": d_joined_beside["mean"] >= 0.01 and d_joined_beside["low"] > 0,
        }
    slim = lambda rows: [{k: v for k, v in r.items() if k != "token_bits"} for r in rows]
    result = dict(
        protocol="references/training_beside_the_mixer_like_text_protocol.md", setting=a.setting, manifest=man, memory=memory,
        smoke_test=bool(man.get("smoke_test")) or a.times != "900,1800",
        chosen={k: dict(step=v["step"], seconds=v["seconds"], dev=v["dev"], test=v["test"], share=v["share"]) for k, v in chosen.items()},
        test_bits_per_character=test,
        differences={"memory minus plain": d_memory_plain, "plain minus joined afterwards": d_plain_joined, "joined afterwards minus trained beside": d_joined_beside},
        seconds_for_joined_afterwards_to_reach_beside={f"at {early:.0f} s": reach_early, f"at {late:.0f} s": reach_late},
        predictions=predictions, held=sum(bool(v) for v in predictions.values()), of=len(predictions),
        curves=dict(plain=slim(plain), beside=slim(beside)),
    )
    budget = max(r["seconds"] for r in plain + beside)
    mem_s = float(memory.get("seconds", 0.0))
    levels = sorted({at(beside, m)["test"]["joined"] for m in (early, late)} | {chosen["plain"]["test"]["network"]})  # exact values: each is reached by its own arm

    def reach(rows, what, q, charge):
        t = first_reaching(rows, what, q)
        return dict(reached=t is not None, seconds=None if t is None else t + charge, not_reached_within=None if t is not None else budget + charge)

    result["memory_pass_seconds"] = mem_s
    result["time_to_quality"] = [
        dict(test_bits_per_character=q,
             plain_network=reach(plain, "network", q, 0.0),
             joined_afterwards=dict(training_only=reach(plain, "joined", q, 0.0), with_memory_pass=reach(plain, "joined", q, mem_s)),
             trained_beside=dict(training_only=reach(beside, "joined", q, 0.0), with_memory_pass=reach(beside, "joined", q, mem_s)))
        for q in levels
    ]
    if a.drop_dev_tail or a.drop_test_head:
        dcut = slice(0, len(pm["dev_frozen"]) - a.drop_dev_tail)
        tcut = slice(max(a.drop_test_head - 1, 0), None)  # entry k of a saved array is token k + 1 of its interval

        def rescored(arm):
            rows = []
            for line in (runs / arm / "log.jsonl").read_text().splitlines():
                rec = json.loads(line)
                z = np.load(runs / arm / "evals" / f"step_{rec['step']:08d}.npz")
                pd_, pt_ = np.maximum(z["dev"].astype(np.float64), 1e-12)[dcut], np.maximum(z["test"].astype(np.float64), 1e-12)[tcut]
                w = fit_share(pm["dev_frozen"][dcut], pd_)
                rows.append(dict(step=rec["step"], dev_network=float(bits(pd_).mean()), dev_joined=float(bits(w * pm["dev_frozen"][dcut] + (1 - w) * pd_).mean()),
                                 network=bits(pt_), joined=bits(w * pm["test_frozen"][tcut] + (1 - w) * pt_)))
            return rows

        sp, sb = rescored("plain"), rescored("beside")
        pick = lambda rows, what: min(rows, key=lambda r: r[what])
        tok = dict(plain=pick(sp, "dev_network")["network"], plain_joined=pick(sp, "dev_joined")["joined"], beside=pick(sb, "dev_joined")["joined"],
                   memory=bits(pm["test_frozen"][tcut]))

        def diff(x, y):
            d = (tok[x] - tok[y]) * per["test"]
            blocks = np.array([d[i : i + 512].mean() for i in range(0, len(d), 512)])
            half = 1.96 * blocks.std(ddof=1) / np.sqrt(len(blocks))
            return dict(mean=float(d.mean()), low=float(blocks.mean() - half), high=float(blocks.mean() + half), blocks=len(blocks))

        result["without_shared_document"] = dict(
            dropped=dict(dev_tail_tokens=a.drop_dev_tail, test_head_tokens=a.drop_test_head),
            test_bits_per_character={k: float(v.mean() * per["test"]) for k, v in tok.items()},
            differences={"memory minus plain": diff("memory", "plain"), "plain minus joined afterwards": diff("plain", "plain_joined"),
                         "joined afterwards minus trained beside": diff("plain_joined", "beside")},
            note="characters per token are those of the whole intervals",
        )
    if a.setting == "B":
        result["decision_training_beside_is_more_efficient"] = bool(predictions[list(predictions)[2]] and reach_late is not None and reach_late >= 1.5 * late) if reach_late is not None else bool(predictions[list(predictions)[2]])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("curves", "manifest")}, indent=1))


if __name__ == "__main__":
    main()
