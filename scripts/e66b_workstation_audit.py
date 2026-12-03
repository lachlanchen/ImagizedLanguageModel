"""Authenticate a terminal E66b run and replay its registered assembler from the saved probabilities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e66b_like_text"
PUB = ROOT / "references/evidence/e66b_like_text"
B_SEAL = ROOT / "references/evidence/e79_station/setting_b_data.json"
SOURCE = ROOT / "artifacts/e66_workstation/source.jsonl"
TOK = ROOT / "artifacts/e66_workstation/tok"
TRAINER = ROOT / "scripts/gpu/train_beside_like_text.py"
ASSEMBLE = ROOT / "scripts/e66b_assemble.py"
PROTOCOL = ROOT / "references/training_beside_the_mixer_like_text_protocol.md"
PINS = {
    TRAINER: "e82a236efdca388a446991da40a442f391b237c35ecf81947fd1eb276b784a59",
    ASSEMBLE: "cdab170caacf9d026af203490784a956b15831f7df1b40d32df6d54d201cc579",
    PROTOCOL: "85b5ee4481da4602fb2645a59c6a1d1f42921c64834cc920f6dd0badfab6e20f",
    ROOT
    / "ilm/mixer.py": "e2550fd49776e32faee1ec08d9325f15bb9feef3ba1ede2025bb2f99ce8be63a",
    B_SEAL: "bd2136e21adfda87432457ebf72033efcd0dc4193bc86d224c8e7c7d66969e4a",
    PUB
    / "split_a.json": "0c09d53e15080567f27f3320b6eed8a2e4c745974ebea8303ded4bb5500513b9",
}
PARAMS = dict(
    hidden=512,
    layers=8,
    heads=8,
    kv_heads=2,
    seq=512,
    batch=32,
    lr=5e-4,
    hours=2,
    eval_minutes=5,
    share=0.3,
    mixer_bits=24,
    seed=0,
)
ARMS = ("plain", "beside")


def check(value, why):
    if not value:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def immutable(path, body):
    if path.exists():
        check(path.read_bytes() == body, "Changed retained receipt " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)


def split(setting):
    for p, h in PINS.items():
        check(digest(p) == h, "Binding changed " + str(p))
    seal = read(PUB / "split_a.json" if setting == "A" else B_SEAL)
    data = WORK / setting
    man = read(data / "manifest.json")
    check(
        seal["manifest"] == man
        and man["setting"] == setting
        and man["smoke_test"] is False
        and man["train_tokens"] == {"A": 50000000, "B": 339389076}[setting]
        and man["test_tokens"] == man["dev_tokens"] == 65536,
        "Incorrect split",
    )
    check(
        digest(SOURCE) == man["file_sha256"]
        and digest(TOK / "tokenizer.json") == man["tokenizer_sha256"],
        "Whole-file or tokenizer digest mismatch",
    )
    for k in ("train_tokens", "dev_tokens", "test_tokens"):
        x = np.load(data / (k + ".npy"), mmap_mode="r", allow_pickle=False)
        check(
            x.dtype == np.int32
            and x.shape == (man[k],)
            and sha256(x).hexdigest() == man["sha256"][k],
            "Payload changed " + k,
        )
    if setting == "A":
        cut = seal["boundary_document"]
        check(cut["dev_tokens"] == 36 and cut["test_tokens"] == 38, "A cut differs")
        return man, (36, 38), cut
    for n, h in seal["files_sha256"].items():
        check(digest(data / n) == h, "Sealed B file changed " + n)
    (cut,) = [c for c in seal["boundary_documents"] if c["dev"] and c["test"]]
    check(
        seal["status"] == "pass"
        and seal["A_training_prefix"]["verified_equal"]
        and man["boundary_line"] is None
        and (cut["dev"], cut["test"]) == (802, 1410),
        "B cut differs",
    )
    return man, (cut["dev"], cut["test"]), cut


def checkpoint(path):
    import torch

    c = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    state = c["model"]
    check(
        state["model.embed_tokens.weight"].data_ptr()
        == state["lm_head.weight"].data_ptr(),
        "Untied embeddings",
    )
    count = sum(n.numel() for k, n in state.items() if k != "lm_head.weight")
    check(
        count == 25829888
        and len(state) == 75
        and len(c["opt"]["state"]) == (74 if c["step"] else 0),
        "Wrong model or optimizer size",
    )
    for i in range(8):
        for name, shape in {
            "self_attn.q_proj": (512, 512),
            "self_attn.k_proj": (128, 512),
            "self_attn.v_proj": (128, 512),
            "mlp.gate_proj": (1408, 512),
        }.items():
            check(
                tuple(state[f"model.layers.{i}.{name}.weight"].shape) == shape,
                "Wrong MiniMind2-Small dimensions",
            )
    check(
        all(v["step"].item() == c["step"] for v in c["opt"]["state"].values())
        and c["sample_state"].dtype == torch.uint8,
        "Wrong optimizer or sampling cursor",
    )
    return c["step"], c["trained_seconds"], count


def verify_terminal(setting, publish):
    from transformers import AutoTokenizer

    man, (dcut, tcut), cut = split(setting)
    run = WORK / ("setting_" + setting)
    data = run / "data"
    check(data.resolve() == (WORK / setting).resolve(), "Wrong linked run data")
    mem = read(data / "memory.json")
    check(
        mem["frozen_read_repeats"] is True
        and mem["mixer_bits"] == 24
        and mem["seconds"] > 0,
        "Memory incomplete",
    )
    with np.load(data / "memory.npz") as m:
        check(
            set(m.files)
            == {"train", "dev_frozen", "test_frozen", "dev_learning", "test_learning"},
            "Incorrect memory members",
        )
        train = m["train"]
        check(
            train.dtype == np.float32 and train.shape == (man["train_tokens"],),
            "Wrong training probability trace",
        )
        for off in range(0, len(train), 1 << 20):
            block = train[off : off + (1 << 20)]
            check(
                np.all(np.isfinite(block) & (block >= 0) & (block <= 1)),
                "Invalid training probabilities",
            )
        del train
        pm = {k: m[k].astype(np.float64)[1:] for k in m.files if k != "train"}
    costs = {}
    probs = {}
    netops = read(
        ROOT / "references/evidence/minimind_baseline/operations_per_token.json"
    )["network"]["operations_per_token_to_train"]
    for arm in ARMS:
        out = run / arm
        rows = [json.loads(s) for s in (out / "log.jsonl").read_bytes().splitlines()]
        step, t, params = checkpoint(out / "checkpoint.pt")
        check(
            len(rows) == 25
            and rows[0]["step"] == 0
            and rows[-1]["step"] == step
            and abs(rows[-1]["trained_seconds"] - t) < 0.051
            and t >= 7200,
            "Incomplete network budget",
        )
        eval_files = {}
        for i, r in enumerate(rows):
            check(
                r["mode"] == arm
                and r["tokens_seen"] == r["step"] * 32 * 512
                and r["memory_seconds"] == mem["seconds"],
                "Wrong sampling exposure or charge",
            )
            if i:
                delta = r["trained_seconds"] - rows[i - 1]["trained_seconds"]
                check(
                    r["step"] > rows[i - 1]["step"]
                    and (0 < delta <= 305 if i == 24 else 299.8 <= delta <= 305),
                    "Wrong evaluation schedule",
                )
            f = out / "evals" / f"step_{r['step']:08d}.npz"
            eval_files[f.name] = digest(f)
            with np.load(f) as z:
                for part in ("dev", "test"):
                    p = z[part].astype(np.float64)
                    check(
                        p.shape == (65535,)
                        and np.all(np.isfinite(p) & (p > 0) & (p <= 1)),
                        "Invalid network probabilities",
                    )
                    for kind in ("frozen", "learning"):
                        weight = r["bits_per_character"]["share_" + kind]
                        bpc = (
                            -np.log2(
                                weight * pm[part + "_" + kind] + (1 - weight) * p
                            ).mean()
                            * 65536
                            / man[part + "_characters"]
                        )
                        check(
                            abs(bpc - r["bits_per_character"][part]["joined_" + kind])
                            < 2e-4,
                            "Recounted join differs",
                        )
        check(
            set(eval_files) == {p.name for p in (out / "evals").glob("step_*.npz")},
            "Unlogged evaluation",
        )
        probs[arm] = eval_files
        tokens = rows[-1]["tokens_seen"]
        costs[arm] = dict(
            checkpoint_sha256=digest(out / "checkpoint.pt"),
            checkpoint_bytes=(out / "checkpoint.pt").stat().st_size,
            log_sha256=digest(out / "log.jsonl"),
            parameters=params,
            optimizer_steps=step,
            network_trained_seconds=t,
            tokens_seen=tokens,
            training_set_equivalents=tokens / man["train_tokens"],
            network_training_operations=tokens * netops,
            evaluations=len(rows),
            charged_seconds_for_registered_fit=t
            + (mem["seconds"] if arm == "beside" else 0),
            charged_seconds_with_memory=t + mem["seconds"],
        )
    with TemporaryDirectory(dir=WORK) as tmp:
        fresh = Path(tmp) / "setting.json"
        subprocess.run(
            [
                sys.executable,
                str(ASSEMBLE),
                "--setting",
                setting,
                "--runs",
                str(run),
                "--drop-dev-tail",
                str(dcut),
                "--drop-test-head",
                str(tcut),
                "--out",
                str(fresh),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        result = read(fresh)
        check(
            not result["smoke_test"]
            and result["without_shared_document"]["dropped"]
            == dict(dev_tail_tokens=dcut, test_head_tokens=tcut),
            "Missing sensitivity",
        )
        private = WORK / f"setting_{setting}.json"
        if private.exists():
            check(
                private.read_bytes() == fresh.read_bytes(),
                "Replayed result differs from first assembly",
            )
        elif setting == "B":
            immutable(private, fresh.read_bytes())
        tokenizer = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
        kept = np.load(data / "test_tokens.npy")[tcut:]
        chars = len(tokenizer.decode(kept.tolist()))
        ratio = (len(kept) / chars) / (65536 / man["test_characters"])
        audit = dict(
            setting=setting,
            parameters=PARAMS,
            manifest_sha256=digest(data / "manifest.json"),
            source_sha256=man["file_sha256"],
            code_sha256={str(p.relative_to(ROOT)): h for p, h in PINS.items()},
            memory_npz_sha256=digest(data / "memory.npz"),
            memory_train_pass_seconds=mem["seconds"],
            memory_file_bytes=(data / "memory.npz").stat().st_size,
            registered_result_sha256=digest(fresh),
            registered_cut=cut,
            sensitivity_retained_test=dict(
                tokens=len(kept),
                characters=chars,
                bits_per_literal_retained_character={
                    k: v * ratio
                    for k, v in result["without_shared_document"][
                        "test_bits_per_character"
                    ].items()
                },
                interpretation="Same saved probabilities after dropping the shared line, with the denominator recomputed from the retained tokens. Later predictions can still use that line as history.",
            ),
            arms=costs,
            evals_sha256=probs,
            operations_convention="Approximate network multiply-adds as registered, excluding normalization, softmax and optimizer. Joined conditions pay the single measured memory pass once each for standalone comparisons.",
        )
        if setting == "A":
            log = (WORK / "owner.log").read_text()
            for arm in ARMS:
                elapsed = [
                    int(m[1])
                    for m in re.finditer(
                        r'^\[\s*(\d+)s\] \{"mode": "' + arm + '"', log, re.M
                    )
                ]
                check(len(elapsed) == 25, "Missing trainer wall-time entries")
                costs[arm]["trainer_wall_seconds_to_last_evaluation_rounded"] = elapsed[
                    -1
                ]
            audit["execution_window"] = {
                "device": "GPU0 RTX 4090 D",
                "admitted_local": "2026-12-03T14:10:11+08:00",
                "owner_exit_local": "2026-12-03T18:50:10+08:00",
                "wall_seconds_after_admission": 16799,
                "memory_process_seconds_to_scores_rounded": 2247,
                "limits": "No per-arm peak GPU, energy or peak process RSS meter was recorded in the original run.",
            }
            check(
                "2026-12-03T14:10:11+08:00" in log
                and "2026-12-03T18:50:10+08:00 owner exit 0" in log,
                "Terminal wall interval changed",
            )
        if publish:
            immutable(PUB / f"setting_{setting}.json", fresh.read_bytes())
            dest = PUB / f"setting_{setting}"
            for arm in ARMS:
                immutable(
                    dest / (arm + ".jsonl"), (run / arm / "log.jsonl").read_bytes()
                )
            for n in ("manifest.json", "memory.json"):
                immutable(dest / n, (data / n).read_bytes())
            immutable(
                dest / "verification.json",
                (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode(),
            )
        return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("setting", choices=["A", "B"])
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    print(json.dumps(verify_terminal(args.setting, args.publish)["arms"], indent=2))
