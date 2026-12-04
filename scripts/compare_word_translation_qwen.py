"""Bind, run and audit the pictured comparator on the word-image translation panel."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess

from scripts import compare_qwen_fresh_translation as frozen
from scripts.etym import word_translation_sources as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/word_translation_qwen"
WORK = ROOT / "artifacts/word_translation_qwen"
RES = ROOT / "references/evidence/visual_word_translation_assessment/reservation.json"
RES_SHA = "8def01aad269968ff62a105c1668cbd28ae0ea55bdccdcd1e96c664d2df87561"
PREP_SHA = "44aa3d7591157d538cf7c84640c2dcfd23bae55901f3575a7e38633b1cdee470"
PROTOCOL = ROOT / "references/word_translation_qwen_protocol.md"
PROTO_SHA = "c757bc95ec148386ddefa0a61d07637f63a94a0d55f6786a1b7568f8b636ceaf"
PRIMARY = ROOT / "references/evidence/visual_word_translation/freeze.json"
CORE_SHA = "b3ac638a3f4a7378cf39a898e0b7b62d6a1547e5fc7b98ecb7fe0069f21ae9d2"


def runtime():
    """Use a private module instance with the new paths; retain the sealed original collector."""
    path = Path(frozen.__file__)
    frozen.validate(path, CORE_SHA)
    spec = spec_from_file_location("word_translation_qwen_runtime", path)
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    core.PUBLIC, core.WORK, core.BLIND = (
        PUBLIC,
        WORK,
        ROOT / "artifacts/word_translation_followup_reading",
    )
    core.PROTOCOL, core.PROTOCOL_SHA = PROTOCOL, PROTO_SHA
    core.RES, core.RES_SHA = RES, RES_SHA
    core.data, core.PREP_SHA, core.PRIMARY = data, PREP_SHA, PRIMARY
    return core


def pin_panel(core):
    sources = core.sources()
    panel = dict(
        protocol_sha256=PROTO_SHA,
        primary_reservation_sha256=RES_SHA,
        preparation_sha256=PREP_SHA,
        collector_sha256=CORE_SHA,
        adapter_sha256=data.H(Path(__file__)),
        request_builder_sha256=data.H(Path(core.previous.__file__)),
        prompt=core.previous.PROMPT,
        options=core.previous.OPTIONS,
        model=core.previous.TAG,
        manifest_sha256=core.previous.MANIFEST_SHA,
        sources=[
            dict(
                id=r.id,
                source_png=sha256(r.png).hexdigest(),
                payload_sha256=sha256(core.dump(core.request(r))).hexdigest(),
            )
            for r in sources
        ],
    )
    core.save(PUBLIC / "panel.json", core.dump(panel))
    return data.H(PUBLIC / "panel.json")


def run(core, primary):
    pin_panel(core)
    frozen.validate(PRIMARY, primary)
    if not (PUBLIC / "hardware.json").exists():
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=name,uuid,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        name, uuid, mib = [s.strip() for s in raw.split(",")]
        core.save(
            PUBLIC / "hardware.json",
            core.dump(dict(gpu=name, uuid=uuid, capacity_mib=int(mib))),
        )
    core.run(primary)
    rows = core.verify()
    freeze = core.read(PUBLIC / "freeze.json")
    calls = [
        dict(
            id=r["id"],
            status=r["status"],
            stop=r["done_reason"],
            wall_seconds=r["seconds"],
            **r["token_counts"],
            **r["durations"],
        )
        for r in rows
    ]
    metrics = {}
    for k in (
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "total_duration",
    ):
        metrics[k + "_seconds"] = sum(r[k] for r in calls if r[k] is not None) / 1e9
    metrics["active_prompt_plus_decode_seconds"] = (
        metrics["prompt_eval_duration_seconds"] + metrics["eval_duration_seconds"]
    )
    metrics["request_wall_seconds"] = sum(
        r["wall_seconds"] for r in calls if r["wall_seconds"] is not None
    )
    metrics["prompt_tokens"] = sum(r["prompt_eval_count"] or 0 for r in calls)
    metrics["completion_tokens"] = sum(r["eval_count"] or 0 for r in calls)
    report = dict(
        panel_sha256=data.H(PUBLIC / "panel.json"),
        freeze_sha256=data.H(PUBLIC / "freeze.json"),
        hardware=core.read(PUBLIC / "hardware.json"),
        resident=freeze["resident"],
        service=freeze["resources"],
        totals=metrics,
        per_call_durations_unit="nanoseconds except wall_seconds",
        calls=calls,
    )
    core.save(PUBLIC / "performance.json", core.dump(report))


def specimens(core):
    result = core.read(PUBLIC / "result.json")
    outputs = {r["id"]: r for r in core.verify()}
    src = {r.id: r for r in core.sources()}
    votes = {v["id"]: v for v in core.read(PUBLIC / "reading/ballot.json")["votes"]}
    mapping = core.read(PUBLIC / "reading/mapping.json")["mapping"]
    with core.ZipFile(PUBLIC / "pixels.zip") as pixels, core.ZipFile(
        PUBLIC / "raw.zip"
    ) as raw:
        for label in ("first_success", "first_failure"):
            ident = result[label]
            if not ident:
                continue
            r = outputs[ident]
            vote = votes[next(k for k, v in mapping.items() if v == ident)]
            folder = PUBLIC / "specimens" / label
            core.save(folder / "source.png", src[ident].png)
            core.save(folder / "answer.png", pixels.read(r["answer_png"] + ".png"))
            core.save(folder / "answer.utf8", raw.read(ident + ".utf8"))
            core.save(
                folder / "case.json",
                core.dump(
                    dict(
                        id=ident,
                        source=src[ident].source_text,
                        answer=r["text"],
                        source_png=r["source_png"],
                        answer_png=r["answer_png"],
                        stop=r["done_reason"],
                        vote=vote,
                    )
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("pin")
    sub.add_parser("run").add_argument("--primary-sha256", required=True)
    sub.add_parser("verify")
    m = sub.add_parser("pack")
    m.add_argument("--primary-ballot-sha256", required=True)
    m.add_argument("--primary-ballot-path", type=Path, required=True)
    sub.add_parser("join").add_argument("--ballot-sha256", required=True)
    args = p.parse_args()
    core = runtime()
    if args.op == "pin":
        print(pin_panel(core))
    elif args.op == "run":
        run(core, args.primary_sha256)
    elif args.op == "verify":
        core.verify()
    elif args.op == "pack":
        core.pack(args.primary_ballot_sha256, args.primary_ballot_path)
    else:
        core.join(args.ballot_sha256)
        specimens(core)
