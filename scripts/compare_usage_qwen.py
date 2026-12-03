"""Run a local quantized visual-language comparator on the original reserved PNGs."""

import argparse
import base64
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from zipfile import ZipFile

import requests

from scripts.assess_visual_usage import hashfile, sampled_ids
from scripts.train_visual_usage import gpu_claim

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = ROOT.parent / "LocalLLM/.local/ollama/bin/ollama"
STORE = ROOT.parent / "LocalLLM/.local/models/ollama"
TAG = "qwen3-vl:8b-instruct-q4_K_M"
MANIFEST = STORE / "manifests/registry.ollama.ai/library/qwen3-vl/8b-instruct-q4_K_M"
MANIFEST_SHA = "0533d74300e4f9bc367d675d4e64ffd073d50ff16a2b4096cc2e8a1cf8c96319"
SOURCE = ROOT / "references/evidence/visual_usage_writer"
FREEZE = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
WORK = ROOT / "artifacts/usage_qwen_reference"
OUT = ROOT / "references/evidence/usage_qwen_reference"
PROMPTS = {
    "free": "The first image shows a Chinese headword. The second image shows its use. Write one short English dictionary definition of the headword as used here. Give only that definition.",
    "choice": "Image 1 shows a Chinese headword. Image 2 shows its use. Images 3 and 4 show English definitions A and B in that order. Which definition fits the headword as used here? Return the requested JSON choice.",
}
SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
    "required": ["choice"],
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


@contextmanager
def local_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(sock.getsockname()[1])
    env = dict(
        os.environ,
        OLLAMA_HOST=address,
        OLLAMA_MODELS=str(STORE),
        OLLAMA_NO_CLOUD="1",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_MAX_LOADED_MODELS="1",
    )
    with (WORK / "ollama.log").open("ab") as log:
        proc = subprocess.Popen(
            [str(OLLAMA), "serve"], env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("Project-owned Ollama exited during startup")
                try:
                    reply = requests.get(
                        "http://" + address + "/api/version", timeout=1
                    )
                    if reply.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Project-owned Ollama did not become ready")
            yield "http://" + address, reply.json()["version"]
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def gather():
    if hashfile(SOURCE / "freeze.json") != FREEZE or hashfile(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Model or source binding differs")
    seal = json.loads((SOURCE / "freeze.json").read_bytes())
    for n, h in seal["files"].items():
        if hashfile(SOURCE / n) != h:
            raise ValueError(n)
    layers = json.loads(MANIFEST.read_bytes())["layers"]
    for layer in layers:
        h = layer["digest"].removeprefix("sha256:")
        if hashfile(STORE / "blobs" / ("sha256-" + h)) != h:
            raise ValueError("Local model blob differs")
    data = json.loads((SOURCE / "emissions.json").read_bytes())["cases"]
    ids = sampled_ids(data)
    cases = {r["id"]: r for r in data}
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    planned = []
    for ident in ids:
        case = cases[ident]
        for x in case["examples"]:
            original = [case["head"], x["png"]]
            for arm in ("free", "choice"):
                images = (
                    original
                    if arm == "free"
                    else original + [c["png"] for c in case["candidates"]]
                )
                planned.append(dict(id=ident, example=x["id"], arm=arm, images=images))
    spec = dict(
        writer_freeze=FREEZE,
        manifest=MANIFEST_SHA,
        model=TAG,
        prompts=PROMPTS,
        schema=SCHEMA,
        requests=planned,
        code=hashfile(Path(__file__)),
        protocol=hashfile(ROOT / "references/usage_qwen_reference_protocol.md"),
    )
    roster = OUT / "plan.json"
    if roster.exists() and json.loads(roster.read_bytes()) != spec:
        raise ValueError("Existing binding differs")
    save(roster, spec)
    if (OUT / "outputs.json").exists():
        raise SystemExit("Terminal comparator outputs already exist")
    log = WORK / "replies.jsonl"
    prior = (
        [json.loads(s) for s in log.read_bytes().splitlines()] if log.exists() else []
    )
    for index, row in enumerate(prior):
        if row["plan"] != hashfile(roster) or row["request"] != planned[index]:
            raise ValueError("Partial run binding differs")
    began = time.monotonic()
    with gpu_claim(), local_server() as (url, version), ZipFile(
        SOURCE / "pixels.zip"
    ) as archive, log.open("a") as stream:
        for call in planned[len(prior) :]:
            mode = call["arm"]
            if time.monotonic() - began > 1200:
                raise TimeoutError("Comparator time limit reached")
            images = []
            for h in call["images"]:
                raw = archive.read(h + ".png")
                if sha256(raw).hexdigest() != h:
                    raise ValueError("Changed input image")
                images.append(base64.b64encode(raw).decode())
            opts = dict(
                temperature=0,
                seed=20261204,
                num_predict=64 if mode == "free" else 24,
                num_ctx=32768,
                num_thread=2,
            )
            payload = dict(
                model=TAG,
                stream=False,
                options=opts,
                keep_alive="10m",
                messages=[dict(role="user", images=images, content=PROMPTS[mode])],
            )
            if mode == "choice":
                payload["format"] = SCHEMA
            res = requests.post(url + "/api/chat", json=payload, timeout=120)
            if not res.ok:
                raise RuntimeError(
                    f"Local visual API rejected request: {res.status_code} {res.text[:256]}"
                )
            obj = res.json()
            row = dict(
                request=call,
                plan=hashfile(roster),
                raw=obj["message"]["content"],
                stop=obj.get("done_reason"),
                eval_count=obj.get("eval_count"),
                prompt_eval_count=obj.get("prompt_eval_count"),
                duration_ns=obj.get("total_duration"),
            )
            prior.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if len(prior) % 12 == 0:
                print(len(prior), "of", len(planned), flush=True)
        resident = requests.get(url + "/api/ps", timeout=5).json()["models"]
        if not any(
            m["digest"] == MANIFEST_SHA and m["size_vram"] > 0 for m in resident
        ):
            raise ValueError("Expected quantized comparator was not resident on GPU")
    save(
        OUT / "outputs.json",
        dict(
            version=version,
            rows=prior,
            resident_bytes=max(m["size_vram"] for m in resident),
            seconds=time.monotonic() - began,
        ),
    )
    print("Output SHA", hashfile(OUT / "outputs.json"), flush=True)


def score(expected):
    from scripts.etym import prepare_kaikki_chinese_senses as data

    path = OUT / "outputs.json"
    if hashfile(path) != expected:
        raise ValueError("Unrecognized comparator output")
    logged = json.loads(path.read_bytes())["rows"]
    refs = {r["id"]: r["targets"] for r in data.dev_refs()}
    sources = {r["id"]: r for r in data.dev_sources()}
    native = {
        r["id"]: r
        for r in json.loads((SOURCE / "emissions.json").read_bytes())["cases"]
    }
    rows = {}
    for entry in logged:
        call = entry["request"]
        ident = call["id"]
        case = native[ident]
        ix = next(
            i for i, x in enumerate(case["examples"]) if x["id"] == call["example"]
        )
        target = refs[ident][ix]
        x = case["examples"][ix]
        k = (ident, ix)
        row = rows.setdefault(
            k,
            dict(
                id=ident,
                example=x["id"],
                target=target,
                ilm=x["choices"]["calibrated"]["index"] == target,
                lexical=x["choices"]["lexical"]["index"] == target,
            ),
        )
        text = entry["raw"].strip()
        if call["arm"] == "choice":
            try:
                letter = json.loads(text)["choice"]
                index = ["A", "B"].index(letter)
            except (ValueError, TypeError, KeyError):
                index = None
            row.update(index=index, qwen=entry["stop"] == "stop" and index == target)
        else:
            row["literal"] = (
                entry["stop"] == "stop"
                and text == sources[ident]["candidates"][target]["text"]
            )
    if len(rows) != 48 or any(
        "literal" not in r or "qwen" not in r for r in rows.values()
    ):
        raise ValueError("Incomplete comparison")
    summary = {}
    ids = list(dict.fromkeys(k[0] for k in rows))
    for arm in ("qwen", "ilm", "lexical", "literal"):
        summary[arm] = dict(
            both=sum(rows[i, 0][arm] and rows[i, 1][arm] for i in ids),
            individual=sum(r[arm] for r in rows.values()),
        )
    for control in ("ilm", "lexical"):
        diffs = [
            int(all(rows[i, j]["qwen"] for j in (0, 1)))
            - int(all(rows[i, j][control] for j in (0, 1)))
            for i in ids
        ]
        summary["vs_" + control] = dict(gains=diffs.count(1), losses=diffs.count(-1))
    save(
        OUT / "score.json",
        dict(outputs_sha256=expected, summary=summary, rows=list(rows.values())),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-output-sha256")
    a = p.parse_args()
    score(a.score_output_sha256) if a.score_output_sha256 else gather()
