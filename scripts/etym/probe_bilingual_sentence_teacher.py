"""Run the sealed whole-sentence teacher qualification without a GPU or held data."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from scripts.etym import bilingual_sentence_supervision as bank

OUT = bank.OUT
MODELS = bank.ROOT.parent / "LocalLLM/.local/models/ollama"
DEFAULT_SERVER = (
    bank.ROOT.parent / "LocalLLM/.local/opt/llama.cpp-b10327/bin/llama-server"
)
MANIFEST = MODELS / "manifests/registry.ollama.ai/library/bge-m3/latest"
MANIFEST_SHA = "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab"
WEIGHT_SHA = "daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c"
LICENSE_SHA = "a406579cd136771c705c521db86ca7d60a6f3de7c9b5460e6193a2df27861bde"
H = bank.data.native.hashfile


def load_inputs(seal):
    bank.require(
        H(OUT / "preparation.json") == seal, "Changed external preparation seal"
    )
    receipt = json.loads((OUT / "preparation.json").read_bytes())
    bank.require(
        H(OUT / "probes.json") == receipt["files"]["probes.json"],
        "Changed source sample",
    )
    spec = json.loads((OUT / "probes.json").read_bytes())
    general = {s for ids in spec["general"].values() for s in ids}
    hard = {s for case in spec["same_head"] for s in case["ids"]}
    want = general | hard
    rows = {p.id: p for p, r in bank.train() if p.id in want}
    bank.require(set(rows) == want, "Missing original source address")
    strings = {s for p in rows.values() for s in (p.zh, p.en)} | {
        rows[k].gloss for k in hard
    }
    return spec, rows, sorted(strings, key=lambda s: sha256(s.encode()).digest())


def teacher():
    bank.require(H(MANIFEST) == MANIFEST_SHA, "Wrong BGE manifest")
    m = json.loads(MANIFEST.read_bytes())
    paths = []
    for item in [m["config"], *m["layers"]]:
        h = item["digest"].split(":")[1]
        p = MODELS / "blobs" / ("sha256-" + h)
        bank.require(
            p.stat().st_size == item["size"] and H(p) == h, "Corrupt encoder layer"
        )
        paths.append(p)
    bank.require(
        paths[1].name == "sha256-" + WEIGHT_SHA
        and paths[2].name == "sha256-" + LICENSE_SHA,
        "Wrong BGE payload",
    )
    return paths[1]


def request(url, payload=None, timeout=5):
    req = Request(
        url,
        None if payload is None else json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def encode(strings, server, model):
    bank.require(len(strings) <= 600, "Too many inputs")
    bank.require(
        0 < len(os.sched_getaffinity(0)) <= 2
        and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"),
        "Use a CPU-only cgroup with <=2 cores",
    )
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = "http://127.0.0.1:" + str(port)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": ""}
    threads = len(os.sched_getaffinity(0))
    args = [
        str(server),
        "-m",
        str(model),
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "none",
        "-ngl",
        "0",
        "--threads",
        str(threads),
        "--threads-batch",
        str(threads),
        "--embedding",
        "--pooling",
        "cls",
        "-np",
        "1",
        "-c",
        "2048",
        "-b",
        "2048",
        "-ub",
        "2048",
        "--no-warmup",
        "--threads-http",
        "1",
    ]
    start = monotonic()
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            while monotonic() - start < 90:
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-3000:])
                try:
                    if request(url + "/health").get("status") == "ok":
                        break
                except (OSError, URLError):
                    pass
                sleep(0.2)
            else:
                raise RuntimeError("Server health deadline")
            outputs = []
            for i in range(0, len(strings), 8):
                remaining = 900 - (monotonic() - start)
                bank.require(remaining > 0, "Encoder time budget exhausted")
                answer = request(
                    url + "/v1/embeddings",
                    {"input": strings[i : i + 8], "model": "local"},
                    timeout=min(90, remaining),
                )
                records = sorted(answer["data"], key=lambda r: r["index"])
                bank.require(
                    [r["index"] for r in records]
                    == list(range(len(strings[i : i + 8]))),
                    "Response permutation",
                )
                outputs.extend(r["embedding"] for r in records)
                if i % 96 == 0:
                    print("TRAIN strings", len(outputs), "/", len(strings), flush=True)
            actual = np.array(outputs, dtype="<f4")
            bank.require(
                actual.shape == (len(strings), 1024) and np.isfinite(actual).all(),
                "Invalid embedding array",
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        log.seek(0)
        diagnostics = [
            line
            for line in log.read().decode(errors="replace").splitlines()
            if any(
                x in line
                for x in (
                    "model type",
                    "pooling type",
                    "CPU_Mapped model buffer size",
                    "n_layer",
                    "offloaded",
                    "model size",
                )
            )
        ][:30]
    elapsed = monotonic() - start
    bank.require(elapsed <= 900, "Encoder exceeded runtime")
    return actual, dict(
        seconds=elapsed,
        threads=threads,
        affinity=sorted(os.sched_getaffinity(0)),
        gpu_layers=0,
        pool="CLS",
        dimension=1024,
        server_sha256=H(server),
        server_version=subprocess.check_output(
            [str(server), "--version"], env=env, stderr=subprocess.STDOUT, text=True
        )
        .strip()
        .splitlines()[-2:],
        model_sha256=WEIGHT_SHA,
        license_layer_sha256=LICENSE_SHA,
        model_manifest_sha256=MANIFEST_SHA,
        diagnostics=diagnostics,
    )


def general_metrics(matrix):
    own = matrix.diagonal()
    mate = np.roll(np.arange(len(own)), -1)
    ranks = (matrix >= own[:, None]).sum(1)
    return dict(
        rows=len(own),
        strict_correct=int((ranks == 1).sum()),
        mrr=float((1 / ranks).mean()),
        mean_own=float(own.mean()),
        mean_cyclic=float(matrix[np.arange(len(own)), mate].mean()),
        mean_margin=float((own - matrix[np.arange(len(own)), mate]).mean()),
    )


def paired_metrics(matrices):
    own = np.diagonal(matrices, axis1=1, axis2=2)
    other = matrices[:, [0, 1], [1, 0]]
    margin = own - other
    paired = margin.sum(axis=1)
    return dict(
        rows=int(margin.size),
        heads=len(own),
        strict_correct=int((margin > 0).sum()),
        both_correct=int((margin > 0).all(1).sum()),
        neither_correct=int((margin <= 0).all(1).sum()),
        correct_assignment=int((paired > 0).sum()),
        assignment_ties=int((paired == 0).sum()),
        usage_ties=int((margin == 0).sum()),
        mean_own=float(own.mean()),
        mean_mate=float(other.mean()),
        mean_margin=float(margin.mean()),
        margin_quantiles=dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                map(float, np.quantile(margin, [0, 0.25, 0.5, 0.75, 1])),
                strict=True,
            )
        ),
    )


def score(spec, rows, strings, raw):
    array = raw.astype(np.float64)
    norms = np.linalg.norm(array, axis=1)
    bank.require(np.all(norms > 0), "Zero vector")
    vectors = dict(zip(strings, array / norms[:, None], strict=True))
    general = {}
    for d, ids in spec["general"].items():
        zh = np.array([vectors[rows[i].zh] for i in ids])
        en = np.array([vectors[rows[i].en] for i in ids])
        m = zh @ en.T
        general[d] = {"zh_en": general_metrics(m), "en_zh": general_metrics(m.T)}
    by_head = []
    fields = {
        "zh_gloss": ("zh", "gloss"),
        "en_gloss": ("en", "gloss"),
        "zh_en": ("zh", "en"),
        "gloss_zh": ("gloss", "zh"),
    }
    for case in spec["same_head"]:
        p = [rows[i] for i in case["ids"]]
        v = {
            k: np.array([vectors[getattr(row, k)] for row in p])
            for k in ("zh", "en", "gloss")
        }
        by_head.append(
            dict(
                head=case["head"],
                ids=case["ids"],
                scores={k: (v[a] @ v[b].T).tolist() for k, (a, b) in fields.items()},
            )
        )
    hard = {
        k: paired_metrics(np.array([r["scores"][k] for r in by_head])) for k in fields
    }
    return general, hard, by_head


def main(args):
    spec, rows, strings = load_inputs(args.seal)
    model = teacher()
    work = bank.ROOT / "artifacts/bilingual_sentence_supervision"
    work.mkdir(exist_ok=True)
    for path in (OUT / "teacher.json", OUT / "teacher_vectors.npy"):
        bank.require(not path.exists(), "Sealed teacher output already exists")
    raw, execution = encode(strings, args.server, model)
    general, hard, by_head = score(spec, rows, strings, raw)
    np.save(OUT / "teacher_vectors.npy", raw, allow_pickle=False)
    bank.dump(
        OUT / "teacher_rows.json",
        dict(
            ordered_string_sha256=[bank.digest(s.encode()) for s in strings],
            same_head=by_head,
        ),
    )
    result = dict(
        preparation_sha256=args.seal,
        probes_sha256=H(OUT / "probes.json"),
        probe_code_sha256=H(Path(__file__)),
        strings=len(strings),
        general=general,
        same_head=hard,
        general_pass=all(
            v["zh_en"]["strict_correct"] >= 24 and v["zh_en"]["mean_margin"] > 0
            for v in general.values()
        ),
        sense_pass=hard["zh_gloss"]["both_correct"] >= 40
        and hard["zh_gloss"]["correct_assignment"] >= 48
        and hard["zh_gloss"]["mean_margin"] > 0,
        execution=execution,
        files={n: H(OUT / n) for n in ("teacher_vectors.npy", "teacher_rows.json")},
    )
    bank.dump(OUT / "teacher.json", result)
    print(
        "Teacher result",
        H(OUT / "teacher.json"),
        result["general_pass"],
        result["sense_pass"],
        hard["zh_gloss"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    main(parser.parse_args())
