"""Run the fixed pictured TLA comparison with the existing local Qwen collector."""

import argparse
import base64
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
from time import monotonic
from zipfile import ZipFile

import requests

from scripts import compare_qwen_fresh_translation as old
from scripts.etym import tla_translation_data as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/tla_qwen_translation"
WORK = ROOT / "artifacts/tla_qwen_translation"
PRIMARY = ROOT / "references/evidence/tla_translation/freeze.json"
PRIMARY_SHA = "a25bc3794fd8f5c3b805c2267706f669fe1b634693a560978b47a071ce47e9fe"
ASSESS = ROOT / "references/evidence/tla_translation_assessment"
PREP_SHA = "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109"
PROTOCOL = ROOT / "references/tla_qwen_translation_protocol.md"
PROMPT = "Translate the pictured ancient Egyptian hieroglyphic sentence into German. Give only the complete German translation."
SPLITS = ("dev", "test")


def payload(src):
    out = old.request(src)
    out["messages"][0]["content"] = PROMPT
    assert base64.b64decode(out["messages"][1]["images"][0]) == src.png
    return out


def runtime():
    path = Path(old.__file__)
    old.validate(
        path, "b3ac638a3f4a7378cf39a898e0b7b62d6a1547e5fc7b98ecb7fe0069f21ae9d2"
    )
    spec = spec_from_file_location("tla_qwen_runtime", path)
    instance = module_from_spec(spec)
    spec.loader.exec_module(instance)
    instance.WORK, instance.PUBLIC, instance.request = WORK, PUBLIC, payload
    return instance


def selected(reservations):
    old.validate(PRIMARY, PRIMARY_SHA)
    primary = old.read(PRIMARY)
    assert {PREP_SHA, *reservations} <= set(primary["bindings"].values())
    for file, expected in primary["files"].items():
        old.validate(PRIMARY.parent / file, expected)
    old.validate(data.RECEIPT, PREP_SHA)
    old.validate(
        PROTOCOL, "771da7865d59dcb7d4b5abbf4fa11134a7f796895c4483b80fe14c2e98ee1ae1"
    )
    panel = []
    for split, name, expected in zip(
        SPLITS, ("reservation.json", "test_reservation.json"), reservations, strict=True
    ):
        path = ASSESS / name
        old.validate(path, expected)
        reservation = old.read(path)
        assert reservation["preparation_sha256"] == PREP_SHA
        wanted = {r["id"]: r for r in reservation["panel"]}
        n = 0
        for src in data.inputs(split):
            if src.id in wanted:
                assert (
                    wanted[src.id]["png_sha256"] == data.H(src.png)
                    and wanted[src.id]["component"] == src.component
                )
                panel.append((split, src))
                n += 1
        assert n == len(wanted) == 24
    return panel


def pins(reservations, panel):
    q = old.previous
    hardware = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=name,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    return dict(
        primary_sha256=PRIMARY_SHA,
        protocol_sha256=data.file_hash(PROTOCOL),
        preparation_sha256=PREP_SHA,
        reservations=dict(zip(SPLITS, reservations)),
        code_sha256=data.file_hash(__file__),
        collector_sha256=data.file_hash(old.__file__),
        renderer_sha256=data.file_hash(q.__file__),
        font_sha256=data.file_hash(q.FONT),
        binary_sha256=old.H(q.OLLAMA),
        model_manifest_sha256=q.MANIFEST_SHA,
        manifest=old.read(q.MANIFEST),
        model=q.TAG,
        options=q.OPTIONS,
        prompt=PROMPT,
        hardware=hardware,
        sources=[
            dict(
                split=s,
                id=r.id,
                source=data.H(r.png),
                request_sha256=data.H(old.dump(payload(r))),
            )
            for s, r in panel
        ],
    )


def stop_reason(record, fields):
    if record["status"] != "ok":
        return "failed"
    return {"stop": "eos", "length": "cap"}.get(fields["done_reason"], "failed")


def run(reservations):
    panel = selected(reservations)
    core = runtime()
    q = core.previous
    for path, h in (
        (q.MANIFEST, q.MANIFEST_SHA),
        (q.OLLAMA, "a094ad449d3cc4352af89802cf1fc076c6fdd15a5e0f0bbe37f2f1563b0e1882"),
        (q.FONT, "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"),
    ):
        old.validate(path, h)
    manifest = old.read(q.MANIFEST)
    for member in [manifest["config"], *manifest["layers"]]:
        h = member["digest"].removeprefix("sha256:")
        old.validate(q.STORE / "blobs" / ("sha256-" + h), h)
    plan = pins(reservations, panel)
    old.save(PUBLIC / "plan.json", old.dump(plan))
    binding = data.file_hash(PUBLIC / "plan.json")
    if (PUBLIC / "freeze.json").is_file():
        return verify(reservations)
    WORK.mkdir(exist_ok=True, parents=True)
    tic = monotonic()
    with core.server() as (url, version):
        for idx, (split, src) in enumerate(panel, 1):
            folder = WORK / split / src.id
            core.collect_one(src, folder, url, binding)
            print(
                idx,
                split,
                src.id,
                old.read(folder / "record.json")["status"],
                flush=True,
            )
        resident = requests.get(url + "/api/ps", timeout=10).json()["models"]
        assert any(
            m["digest"] == q.MANIFEST_SHA and m["size_vram"] > 0 for m in resident
        )
    seconds = monotonic() - tic
    group = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::", 1)[1].lstrip("/")
    resources = {
        k: (group / k).read_text().strip()
        for k in (
            "memory.max",
            "memory.peak",
            "memory.swap.peak",
            "cpu.max",
            "cpu.stat",
        )
    }
    resources.update(
        cpu_affinity=sorted(os.sched_getaffinity(0)), server_lifetime_seconds=seconds
    )
    cases = []
    images = {}
    bodies = {}
    for split, src in panel:
        folder = WORK / split / src.id
        record = old.read(folder / "record.json")
        raw = (
            (folder / "http.bin").read_bytes()
            if (folder / "http.bin").exists()
            else b""
        )
        fields = core.raw_fields(raw)
        text = fields["text"].encode()
        answer = q.render(fields["text"])
        x, y = data.H(src.png), data.H(answer)
        um, hm = split + "/" + src.id + ".utf8", split + "/" + src.id + ".http"
        images[x + ".png"] = src.png
        images[y + ".png"] = answer
        bodies[um] = text
        bodies[hm] = raw
        cases.append(
            dict(
                id=src.id,
                split=split,
                source=x,
                png=y,
                stop=stop_reason(record, fields),
                utf8_member=um,
                http_member=hm,
                utf8_sha256=data.H(text),
                http_sha256=data.H(raw),
                **record,
                **fields,
            )
        )
    old.save(PUBLIC / "responses.json", old.dump({"cases": cases}))
    old.save(PUBLIC / "pixels.zip", core.archive(images))
    old.save(PUBLIC / "raw.zip", core.archive(bodies))
    names = ("plan.json", "responses.json", "pixels.zip", "raw.zip")
    old.save(
        PUBLIC / "freeze.json",
        old.dump(
            dict(
                files={n: data.file_hash(PUBLIC / n) for n in names},
                preparation_sha256=PREP_SHA,
                reservations=dict(zip(SPLITS, reservations)),
                resources=resources,
                resident=resident,
                ollama_version=version,
                stops=Counter(r["stop"] for r in cases),
                token_counts={
                    k: sum((r["token_counts"][k] or 0) for r in cases)
                    for k in cases[0]["token_counts"]
                },
                duration_seconds={
                    k: sum((r["durations"][k] or 0) for r in cases) / 1e9
                    for k in cases[0]["durations"]
                },
            )
        ),
    )
    return verify(reservations)


def verify(reservations):
    panel = selected(reservations)
    seal = old.read(PUBLIC / "freeze.json")
    assert (
        seal["reservations"] == dict(zip(SPLITS, reservations))
        and seal["preparation_sha256"] == PREP_SHA
    )
    for n, h in seal["files"].items():
        old.validate(PUBLIC / n, h)
    cases = old.read(PUBLIC / "responses.json")["cases"]
    plan = old.read(PUBLIC / "plan.json")
    with ZipFile(PUBLIC / "raw.zip") as raw, ZipFile(PUBLIC / "pixels.zip") as png:
        for (split, src), r, req in zip(panel, cases, plan["sources"], strict=True):
            assert (split, src.id, data.H(src.png)) == (
                r["split"],
                r["id"],
                r["source"],
            )
            assert req == dict(
                split=split,
                id=src.id,
                source=r["source"],
                request_sha256=data.H(old.dump(payload(src))),
            )
            body = raw.read(r["http_member"])
            utf8 = raw.read(r["utf8_member"])
            fields = old.raw_fields(body)
            assert fields["text"].encode() == utf8 and r["text"] == utf8.decode()
            assert (data.H(body), data.H(utf8)) == (r["http_sha256"], r["utf8_sha256"])
            assert all(r[k] == v for k, v in fields.items()) and r[
                "stop"
            ] == stop_reason(r, fields)
            assert png.read(r["source"] + ".png") == src.png
            reply = old.previous.render(r["text"])
            assert data.H(reply) == r["png"] and png.read(r["png"] + ".png") == reply
    return data.file_hash(PUBLIC / "freeze.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "verify"))
    parser.add_argument("--dev-sha256", required=True)
    parser.add_argument("--test-sha256", required=True)
    a = parser.parse_args()
    print((run if a.operation == "run" else verify)((a.dev_sha256, a.test_sha256)))
