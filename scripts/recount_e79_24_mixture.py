"""Independent single-core recount of two E79 mixture comparisons from saved arrays."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
DATA = ROOT / "artifacts/e66b_like_text"
RUN = ROOT / "artifacts/e79_station/table_24"
PARTIAL = EVIDENCE / "e79_learner_over_like_text/result_24_only.json"
TOKENIZER = ROOT / "artifacts/e66_workstation/tok/tokenizer.json"
DEST = EVIDENCE / "e79_24_mixture_recount/result.json"


def read(p):
    return json.loads(p.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def count_chars(tokenizer, ids):
    return len(tokenizer.decode(ids.tolist(), skip_special_tokens=False))


def cross_doc(roster, manifest, known):
    pos = 0
    boundary = manifest["boundary_line"]
    for row in roster:
        if boundary is not None and row["line"] >= boundary:
            continue
        end = pos + row["tokens"]
        if pos < 65536 < end:
            record = dict(
                line=row["line"],
                sha256=row["sha256"],
                dev_cut=65536 - pos,
                test_cut=end - 65536,
            )
            check(
                (record["line"], record["dev_cut"], record["test_cut"]) == known,
                "Crossing document disagrees with registered roster",
            )
            return record
        pos = end
    raise ValueError("Missing crossing document")


def selection(network, masks):
    # Read each original DEV probability vector once. Original order resolves exact ties.
    table = []
    for step, path in network:
        with np.load(path, allow_pickle=False) as f:
            prob = f["dev"].astype("float64")
        check(
            prob.shape == (65535,)
            and np.all(np.isfinite(prob) & (prob > 0) & (prob <= 1)),
            "Invalid DEV probabilities",
        )
        loss = -np.log2(np.maximum(prob, 1e-12))
        table.append(
            dict(step=step, **{k: float(loss[v].mean()) for k, v in masks.items()})
        )
    return table


def paired_gain(d):
    blocks = len(d) // 512
    means = d[: blocks * 512].reshape(blocks, 512).mean(axis=1)
    gain = float(d.mean())
    half = 1.96 * float(means.std(ddof=1)) / np.sqrt(blocks)
    return dict(
        mean=gain,
        lo=gain - half,
        hi=gain + half,
        blocks=blocks,
        tail_in_mean_only=len(d) % 512,
    )


def point(learner, network, dev, test, ratio):
    with np.load(network, allow_pickle=False) as f:
        pn = {
            k: np.maximum(f[k].astype("float64")[m], 1e-12)
            for k, m in (("dev", dev), ("test", test))
        }
    for v in pn.values():
        check(
            np.all(np.isfinite(v) & (v > 0) & (v <= 1)), "Invalid network probability"
        )
    pm = {
        k: np.maximum(np.exp2(-learner[k][m]), 1e-12)
        for k, m in (("dev", dev), ("test", test))
    }
    w = 0.5
    for _ in range(60):
        responsibility = w * pm["dev"] / (w * pm["dev"] + (1 - w) * pn["dev"])
        w = float(np.mean(responsibility))
    net = -np.log2(pn["test"])
    mixture = -np.log2((1 - w) * pn["test"] + w * pm["test"])
    gain = paired_gain((net - mixture) * ratio)
    return dict(
        learner_share=w,
        network_bpc=float(net.mean() * ratio),
        mixture_bpc=float(mixture.mean() * ratio),
        learner_bpc=float(learner["test"][test].mean() * ratio),
        gain_bpc=gain,
        gain_bits_per_target=paired_gain(net - mixture),
        p7_pass=bool(gain["mean"] >= 0.10 and gain["lo"] > 0),
    )


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use a single pinned core")
    public = read(PARTIAL)
    frozen = read(RUN / "finished.json")
    ledger = RUN / "measurements.jsonl"
    check(
        sha(ledger) == frozen["ledger_sha256"] and frozen["bits"] == 24,
        "Changed 2^24 run",
    )
    eval_records = {
        r["tokens"]: r for r in map(json.loads, ledger.read_bytes().splitlines())
    }
    splitter = EVIDENCE / "e79_station/setting_b_data.json"
    b_meta = read(splitter)
    roster_path = DATA / "B/roster.jsonl"
    check(
        sha(roster_path) == b_meta["files_sha256"]["roster.jsonl"],
        "Changed source record ordinals",
    )
    roster = list(map(json.loads, roster_path.read_bytes().splitlines()))
    decoder = Tokenizer.from_file(str(TOKENIZER))
    result = {}
    inputs = {}

    def bind(p):
        h = sha(p)
        inputs[str(p.relative_to(ROOT))] = h
        return h

    a_split = EVIDENCE / "e66b_like_text/split_a.json"
    for p in (
        PARTIAL,
        RUN / "finished.json",
        ledger,
        RUN / "run.json",
        TOKENIZER,
        splitter,
        a_split,
        roster_path,
        Path(__file__).resolve(),
    ):
        bind(p)
    for setting, n, prefix in (("A", 50_000_000, "also_"), ("B", 339_389_076, "")):
        net_dir = DATA / ("setting_" + setting) / "plain"
        folder = DATA / setting
        manifest = read(folder / "manifest.json")
        config = read(RUN / "run.json")
        cfg = config["also"] if setting == "A" else config
        check(
            bind(folder / "manifest.json") == cfg["manifest_sha256"],
            "Wrong token manifest",
        )
        check(
            manifest["train_tokens"] == n
            and inputs[str(TOKENIZER.relative_to(ROOT))]
            == manifest["tokenizer_sha256"],
            "Wrong data or tokenizer",
        )
        ids = {
            k: np.load(folder / (k + "_tokens.npy"), allow_pickle=False)
            for k in ("dev", "test")
        }
        for k, v in ids.items():
            check(
                v.shape == (65536,)
                and hashlib.sha256(v.tobytes()).hexdigest()
                == manifest["sha256"][k + "_tokens"]
                and count_chars(decoder, v) == manifest[k + "_characters"],
                "Token/character recount mismatch",
            )
        if setting == "A":
            c = read(a_split)["boundary_document"]
            known = (c["zero_based_source_line"], c["dev_tokens"], c["test_tokens"])
            cert = EVIDENCE / "e66b_like_text/setting_A/verification.json"
            pins = read(cert)["evals_sha256"]["plain"]
            logpin = read(cert)["arms"]["plain"]["log_sha256"]
        else:
            c = next(r for r in b_meta["boundary_documents"] if r["dev"] and r["test"])
            known = (c["line"], c["dev"], c["test"])
            cert = EVIDENCE / "e66b_like_text/setting_B_plain_completed.json"
            pins = read(cert)["evals_sha256"]
            logpin = read(cert)["ordinary_log_sha256"]
        bind(cert)
        doc = cross_doc(roster, manifest, known)
        source = RUN / "evals" / f"at_{n}.npz"
        check(
            bind(source) == eval_records[n]["eval_sha256"]
            and eval_records[n]["binding"] == frozen["binding"],
            "Changed learner archive",
        )
        with np.load(source, allow_pickle=False) as f:
            learner = {k: f[prefix + k + "_frozen"].astype("float64")[1:] for k in ids}
        check(
            all(
                v.shape == (65535,) and np.all(np.isfinite(v) & (v >= 0))
                for v in learner.values()
            ),
            "Wrong frozen losses",
        )
        netlog = net_dir / "log.jsonl"
        check(bind(netlog) == logpin, "Changed network log")
        rows = list(map(json.loads, netlog.read_bytes().splitlines()))
        network = [
            (r["step"], net_dir / "evals" / f"step_{r['step']:08d}.npz") for r in rows
        ]
        check(
            len(network) == len(pins) == 25
            and all(bind(p) == pins[p.name] for _, p in network),
            "Changed probability archives",
        )
        original_targets = np.arange(1, 65536)
        raw_ranges = {
            "all": dict(dev=(0, 65536), test=(0, 65536)),
            "without_crossing": dict(
                dev=(0, 65536 - doc["dev_cut"]), test=(doc["test_cut"], 65536)
            ),
        }
        masks = {
            label: {
                k: (original_targets >= lo) & (original_targets < hi)
                for k, (lo, hi) in parts.items()
            }
            for label, parts in raw_ranges.items()
        }
        curve = selection(
            network, {label: pair["dev"] for label, pair in masks.items()}
        )
        out = {"crossing_document": doc, "dev_checkpoint_bits_per_target": curve}
        for label, parts in raw_ranges.items():
            best = min(curve, key=lambda r: r[label])
            path = dict(network)[best["step"]]
            denominations = {}
            for k, (lo, hi) in parts.items():
                raw = ids[k][lo:hi]
                scored = ids[k][1:][masks[label][k]]
                chars = count_chars(decoder, raw)
                denominations[k] = dict(
                    original_token_interval=[lo, hi],
                    retained_tokens=len(raw),
                    retained_characters=chars,
                    scored_targets=len(scored),
                    decoded_scored_characters=count_chars(decoder, scored),
                    retained_factor=len(raw) / chars,
                    original_factor=65536 / manifest[k + "_characters"],
                )
            den = denominations["test"]
            r = point(
                learner,
                path,
                masks[label]["dev"],
                masks[label]["test"],
                den["retained_factor"],
            )
            r.update(
                selected_step=best["step"],
                denominators=denominations,
                original_factor_gain_bpc=r["gain_bits_per_target"]["mean"]
                * den["original_factor"],
            )
            if label == "all":
                orig = public["against_the_network"][setting]["prediction_7"]
                check(
                    r["selected_step"] == orig["step"] and r["p7_pass"] == orig["held"],
                    "Wrong registered decision",
                )
                errors = [
                    abs(r[k] - orig[j])
                    for k, j in (
                        ("learner_share", "share_of_the_learner"),
                        ("network_bpc", "network"),
                        ("mixture_bpc", "joined"),
                    )
                ]
                errors.extend(
                    abs(r["gain_bpc"][x] - orig["gain"][x])
                    for x in ("mean", "lo", "hi", "blocks")
                )
                r["max_published_discrepancy"] = max(errors)
                check(max(errors) < 1e-10, "Published comparison differs")
            out[label] = r
        result[setting] = out
    receipt = dict(
        settings=result,
        bindings=inputs,
        scope="Frozen saved probabilities. The crossing-document sensitivity removes scored targets only. Later contexts still contain earlier tokens. Published BPC convention uses the raw interval's token-to-decoded-character ratio, although the original first token has no prediction.",
    )
    raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    DEST.parent.mkdir(exist_ok=True, parents=True)
    if DEST.exists():
        check(DEST.read_bytes() == raw, "Different receipt")
    else:
        DEST.write_bytes(raw)
    for s, out in result.items():
        for k in ("all", "without_crossing"):
            r = out[k]
            print(
                s,
                k,
                r["selected_step"],
                r["learner_share"],
                r["network_bpc"],
                r["mixture_bpc"],
                r["gain_bpc"],
                r["denominators"],
            )
    print(sha(DEST))


if __name__ == "__main__":
    run()
