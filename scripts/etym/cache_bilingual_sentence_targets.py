"""Prepare, encode, verify or read resumable English TRAIN sentence-vector targets."""

from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
from time import monotonic, sleep
from urllib.error import URLError

import numpy as np

from scripts.etym import bilingual_sentence_supervision as corpus
from scripts.etym.bilingual_visual_pairs import PREPARATION_SHA256
from scripts.etym import probe_bilingual_sentence_teacher as pilot

ROOT = corpus.ROOT
DEFAULT = ROOT / "artifacts/bilingual_sentence_targets"
SHARD = 256
DIM = 1024
H = corpus.data.native.hashfile
require = corpus.require


def json_file(path):
    return json.loads(path.read_bytes())


def hash_text(text):
    return corpus.digest(text.encode("utf8"))


def indexed_texts(labels, base_keys=()):
    """Deduplicate identical strings; length order reduces padding; base indices are immutable."""
    by_sha = {}
    for _, text in labels:
        key = hash_text(text)
        require(
            text and by_sha.setdefault(key, text) == text, "Conflicting English string"
        )
    base = {k: i for i, k in enumerate(base_keys)}
    keys = sorted(by_sha.keys() - base.keys(), key=lambda k: (len(by_sha[k]), k))
    return keys, [by_sha[k] for k in keys], base


def make_plan(kind, base_keys=()):
    p = corpus.OUT / "preparation.json"
    require(H(p) == PREPARATION_SHA256, "Wrong bilingual TRAIN preparation")
    ledger = corpus.OUT / "train.jsonl.gz"
    require(
        H(ledger) == json_file(p)["files"][ledger.name], "Wrong bilingual TRAIN ledger"
    )
    corpus.auth(("kaikki", "tatoeba"))
    dictionary = list(corpus.data.native.read_rows(corpus.SOURCE["kaikki"]))
    if kind == "gloss":
        labels = [("kaikki/" + r["id"], r["gloss"]) for r in dictionary]
        require(
            len(labels) == 36808 and all(t for _, t in labels),
            "Incomplete Kaikki TRAIN gloss table",
        )
    else:
        tatoeba = json_file(corpus.SOURCE["tatoeba"])
        translations = {"kaikki/" + r["id"]: r["translation"] for r in dictionary}
        labels = []
        for r in corpus.data.native.read_rows(ledger):
            if r["domain"] == "tatoeba":
                t = corpus.data.clean(tatoeba[int(r["address"])]["text"][0])
            elif r["domain"] == "kaikki":
                t = translations[r["id"]]
            else:
                continue
            labels.append((r["id"], t))
        require(len(labels) == 60652, "Incomplete natural translation cohort")
    require(len({i for i, _ in labels}) == len(labels), "Duplicate row ID")
    keys, texts, base = indexed_texts(labels, base_keys)
    local = {k: i for i, k in enumerate(keys)}
    mapped = []
    for rid, text in labels:
        k = hash_text(text)
        table, index = ("translation", base[k]) if k in base else (kind, local[k])
        mapped.append(dict(id=rid, table=table, index=index))
    return keys, texts, mapped


@contextmanager
def lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".owner.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_plan(root, kind):
    folder = root / kind / "plan"
    receipt = json_file(folder / "manifest.json")
    require(
        receipt["kind"] == kind and receipt["preparation_sha256"] == PREPARATION_SHA256,
        "Wrong plan",
    )
    for name, h in receipt["files"].items():
        require(H(folder / name) == h, "Changed " + name)
    return receipt, (folder / "keys.txt").read_text().splitlines()


def layout(root, kind):
    if kind == "translation":
        return make_plan(kind), None
    _, keys = read_plan(root, "translation")
    return make_plan(kind, keys), H(root / "translation/plan/manifest.json")


def prepare(root, kind):
    (keys, texts, rows), base = layout(root, kind)
    dest = root / kind / "plan"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "plan"
        stage.mkdir()
        (stage / "keys.txt").write_text("".join(k + "\n" for k in keys))
        corpus.json_rows(stage / "rows.jsonl.gz", rows)
        m = dict(
            kind=kind,
            preparation_sha256=PREPARATION_SHA256,
            base_plan_sha256=base,
            fields="exact cleaned UTF-8, no prefix",
            dtype="<f4",
            dimension=DIM,
            shard_rows=SHARD,
            row_count=len(rows),
            unique_new_strings=len(texts),
            domains=dict(Counter(r["id"].split("/")[0] for r in rows)),
            row_tables=dict(Counter(r["table"] for r in rows)),
            vector_payload_bytes=4 * DIM * len(texts),
            files={n: H(stage / n) for n in ("keys.txt", "rows.jsonl.gz")},
        )
        corpus.dump(stage / "manifest.json", m)
        if dest.exists():
            existing, _ = read_plan(root, kind)
            require(existing == m, "Plan already exists with different inputs")
        else:
            stage.rename(dest)
    print(json.dumps(m), H(dest / "manifest.json"), flush=True)


@dataclass(frozen=True)
class Settings:
    device: str
    threads: int
    batch: int
    server: Path


@contextmanager
def backend(settings, model, deadline, log):
    with closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = "http://127.0.0.1:" + str(port)
    cpu = settings.device == "cpu"
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        require(
            env.get("CUDA_VISIBLE_DEVICES", "").isdigit(),
            "Expose the single approved physical GPU",
        )
    command = [
        str(settings.server),
        "-m",
        str(model),
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "none" if cpu else "CUDA0",
        "-ngl",
        "0" if cpu else "999",
        "-t",
        str(settings.threads),
        "-tb",
        str(settings.threads),
        "--embedding",
        "--pooling",
        "cls",
        "-np",
        "1",
        "-c",
        "4096",
        "-b",
        "4096",
        "-ub",
        "4096",
        "--threads-http",
        "1",
        "--no-warmup",
    ]
    with log.open("ab") as stream:
        proc = subprocess.Popen(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
        try:
            ready_by = min(deadline, monotonic() + 120)
            while monotonic() < ready_by:
                require(proc.poll() is None, "Encoder exited. See local backend.log")
                try:
                    if pilot.request(url + "/health").get("status") == "ok":
                        break
                except (OSError, URLError):
                    pass
                sleep(0.2)
            else:
                raise TimeoutError("Encoder startup deadline")

            def vectors(strings):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Registered invocation time elapsed")
                response = pilot.request(
                    url + "/v1/embeddings",
                    {"input": strings, "model": "local"},
                    timeout=min(120, remaining),
                )
                records = sorted(response["data"], key=lambda r: r["index"])
                require(
                    [r["index"] for r in records] == list(range(len(strings))),
                    "Embedding alignment",
                )
                return [r["embedding"] for r in records]

            yield vectors
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def normalize(rows):
    m = np.asarray(rows, dtype=np.float64)
    require(
        m.ndim == 2 and m.shape[1] == DIM and np.isfinite(m).all(),
        "Invalid unsigned encoder response",
    )
    norms = np.linalg.norm(m, axis=1)
    require((norms > 0).all(), "Zero vector")
    return np.asarray(m / norms[:, None], dtype="<f4")


def validate_shard(path, start, stop, binding):
    receipt = json_file(path / "receipt.json")
    require(
        (receipt["start"], receipt["stop"], receipt["binding_sha256"])
        == (start, stop, binding),
        "Wrong vector shard",
    )
    addr = path / "vectors.npy"
    require(H(addr) == receipt["array_sha256"], "Vector shard digest differs")
    m = np.load(addr, allow_pickle=False, mmap_mode="r")
    require(
        m.shape == (stop - start, DIM)
        and m.dtype == np.dtype("<f4")
        and np.allclose(
            np.linalg.norm(m.astype(np.float64), axis=1), 1, atol=2e-7, rtol=0
        ),
        "Invalid unit vectors",
    )
    return H(path / "receipt.json")


def save_shard(folder, start, stop, rows, binding):
    with tempfile.TemporaryDirectory(dir=folder) as td:
        stage = Path(td) / "ready"
        stage.mkdir()
        a = normalize(rows)
        require(a.shape[0] == stop - start, "Missing target vector")
        np.save(stage / "vectors.npy", a, allow_pickle=False)
        corpus.dump(
            stage / "receipt.json",
            dict(
                start=start,
                stop=stop,
                binding_sha256=binding,
                array_sha256=H(stage / "vectors.npy"),
            ),
        )
        validate_shard(stage, start, stop, binding)
        stage.rename(folder / f"{start:07d}")


def intervals(n):
    return ((i, min(n, i + SHARD)) for i in range(0, n, SHARD))


def binding_rows(root, kind):
    home = root / kind
    plan, keys = read_plan(root, kind)
    if kind == "gloss":
        require(
            plan["base_plan_sha256"] == H(root / "translation/plan/manifest.json"),
            "Base index changed",
        )
    require(plan["unique_new_strings"] == len(keys) == len(set(keys)), "Invalid index")
    record = json_file(home / "binding.json")
    require(
        record["plan_sha256"] == H(home / "plan/manifest.json")
        and record["model_sha256"] == pilot.WEIGHT_SHA,
        "Wrong target binding",
    )
    return len(keys), H(home / "binding.json")


def verify(root, kind):
    home = root / kind
    n, b = binding_rows(root, kind)
    hashes = {
        f"{i:07d}": validate_shard(home / "shards" / f"{i:07d}", i, j, b)
        for i, j in intervals(n)
    }
    rc = json_file(home / "complete.json")
    require(
        rc == dict(strings=n, binding_sha256=b, shard_receipts=hashes),
        "Incomplete target bank",
    )
    if kind == "gloss":
        require(
            json_file(home / "binding.json")["translation_cache_sha256"]
            == verify(root, "translation"),
            "Referenced translation cache was replaced",
        )
    return H(home / "complete.json")


def encode(root, kind, settings, plan_sha, max_seconds, base_seal=None):
    home = root / kind
    require(H(home / "plan/manifest.json") == plan_sha, "Wrong externally bound plan")
    plan, ordered = read_plan(root, kind)
    (keys, strings, rows), base = layout(root, kind)
    require(
        keys == ordered and plan["base_plan_sha256"] == base,
        "Changed TRAIN strings or base table",
    )
    stored = corpus.data.native.read_rows(home / "plan/rows.jsonl.gz")
    require(
        all(a == b for a, b in zip(rows, stored, strict=True)), "Row addresses differ"
    )
    if kind == "gloss":
        require(
            base_seal and verify(root, "translation") == base_seal,
            "Wrong base translation seal",
        )
    if (home / "complete.json").exists():
        print("Verified existing complete cache", verify(root, kind))
        return
    model = pilot.teacher()
    physical = (
        "cpu" if settings.device == "cpu" else os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    if settings.device == "cuda":
        require(physical is not None and physical.isdigit(), "Expose exactly one GPU")
    record = dict(
        plan_sha256=plan_sha,
        translation_cache_sha256=base_seal if kind == "gloss" else None,
        model_sha256=pilot.WEIGHT_SHA,
        manifest_sha256=pilot.MANIFEST_SHA,
        server_sha256=H(settings.server),
        implementation_sha256=H(Path(__file__)),
        pool="cls",
        normalization="float64 L2, stored little endian float32",
        device=settings.device,
        physical=physical,
        threads=settings.threads,
        batch=settings.batch,
        ctx=4096,
        ubatch=4096,
    )
    if kind == "gloss":
        original = json_file(root / "translation/binding.json")
        for k in (
            "model_sha256",
            "server_sha256",
            "pool",
            "normalization",
            "device",
            "physical",
            "threads",
            "batch",
            "ctx",
            "ubatch",
        ):
            require(
                record[k] == original[k],
                "Gloss backend differs from translation backend in " + k,
            )
    bind = home / "binding.json"
    if bind.exists():
        require(
            json_file(bind) == record, "Cannot mix embedding configurations in one bank"
        )
    else:
        temp = bind.with_suffix(".tmp")
        corpus.dump(temp, record)
        temp.replace(bind)
    folder = home / "shards"
    folder.mkdir(exist_ok=True)
    b = H(bind)
    hashes = {}
    needed = []
    for i, j in intervals(len(keys)):
        path = folder / f"{i:07d}"
        if path.exists():
            hashes[path.name] = validate_shard(path, i, j, b)
        else:
            needed.append((i, j))
    if needed:
        with backend(
            settings, model, monotonic() + max_seconds, home / "backend.log"
        ) as vectors:
            for i, j in needed:
                batch = []
                for k in range(i, j, settings.batch):
                    batch.extend(vectors(strings[k : min(j, k + settings.batch)]))
                save_shard(folder, i, j, batch, b)
                hashes[f"{i:07d}"] = H(folder / f"{i:07d}" / "receipt.json")
                print(kind, j, "/", len(keys), flush=True)
    temp = home / "complete.tmp"
    corpus.dump(
        temp,
        dict(
            strings=len(keys),
            binding_sha256=b,
            shard_receipts=dict(sorted(hashes.items())),
        ),
    )
    temp.replace(home / "complete.json")
    print("Verified terminal cache", verify(root, kind))


class Targets:
    """Read normalized vectors by the original row ID after authenticating the requested bank."""

    def __init__(self, root, kind="translation", *, expected_sha256):
        self.root = Path(root)
        require(
            verify(self.root, kind) == expected_sha256, "Wrong terminal target receipt"
        )
        self.rows = {
            r["id"]: (r["table"], r["index"])
            for r in corpus.data.native.read_rows(
                self.root / kind / "plan/rows.jsonl.gz"
            )
        }
        self.shards = {}

    def __getitem__(self, row_id):
        table, i = self.rows[row_id]
        start = i // SHARD * SHARD
        if (table, start) not in self.shards:
            self.shards[table, start] = np.load(
                self.root / table / "shards" / f"{start:07d}" / "vectors.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
        return self.shards[table, start][i - start]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "encode", "verify"))
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--kind", choices=("translation", "gloss"), default="translation")
    p.add_argument("--plan-sha256")
    p.add_argument(
        "--base-sha256",
        help="Terminal translation cache SHA required for optional gloss targets",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--server", type=Path, default=pilot.DEFAULT_SERVER)
    p.add_argument("--threads", type=int, choices=(1, 2), default=2)
    p.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32), default=16)
    p.add_argument("--max-seconds", type=int, default=900)
    a = p.parse_args()
    if a.command == "verify":
        print(verify(a.root, a.kind))
        return

    def stop(*_):
        raise SystemExit("Stopped; completed shards are reusable")

    signal.signal(signal.SIGTERM, stop)
    with lock(a.root):
        if a.command == "prepare":
            prepare(a.root, a.kind)
        else:
            require(
                a.plan_sha256 and a.max_seconds > 0,
                "Provide the frozen plan and a positive time budget",
            )
            encode(
                a.root,
                a.kind,
                Settings(a.device, a.threads, a.batch, a.server),
                a.plan_sha256,
                a.max_seconds,
                a.base_sha256,
            )


if __name__ == "__main__":
    main()
