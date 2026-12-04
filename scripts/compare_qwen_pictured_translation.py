"""Run, mask and score the registered same-32 local visual translation comparator."""

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
from tempfile import TemporaryDirectory
import textwrap
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests

from scripts.compare_usage_qwen import OLLAMA, STORE, TAG, MANIFEST, MANIFEST_SHA
from scripts.etym import visual_translation_partition as split
from scripts.review_visual_sentence_translation import RUBRIC, visible, rate_pairs
from scripts.diagnose_visual_dictionary_head_query import put
from scripts.write_visual_usage import png

ROOT = split.corpus.ROOT
PUBLIC = ROOT / "references/evidence/qwen_pictured_translation"
WORK = ROOT / "artifacts/qwen_pictured_translation"
PROTOCOL = ROOT / "references/qwen_pictured_translation_protocol.md"
RES = (
    ROOT / "references/evidence/visual_sentence_translation_assessment/reservation.json"
)
PROJECTION = split.PUBLIC / "review_source_readings.json"
H = split.H
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
PROMPT = "Translate the Chinese input into English. Give only the complete English translation."
OPTIONS = dict(
    temperature=0, seed=20261212, num_ctx=32768, num_predict=256, num_thread=2
)
ARMS = ("pictured", "typed")
DOMAINS = ("tatoeba", "kaikki")
SEAL = "edcfc915ab72a2b8550a4bef0b8fbc8eb05c4c668e854ab0cc4d51f8a793633c"


def dump(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


def read(path):
    return json.loads(path.read_bytes())


def save(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing file differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def validate(path, h):
    if H(path) != h:
        raise ValueError(f"Binding differs: {path}")


def plan():
    pins = {
        RES: "bf63b0e50113bcfb9a8d0de9dcd9321b0ef0366dd7d5907c4f2fb51d25c59b92",
        PROJECTION: "d57f6230aa006eea5951e91ac5d1d6b4fbbd867302e1a0f4418ac9afecc93727",
        split.RECEIPT: "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0",
        ROOT / "references/evidence/visual_sentence_translation/freeze.json": SEAL,
        OLLAMA: "a094ad449d3cc4352af89802cf1fc076c6fdd15a5e0f0bbe37f2f1563b0e1882",
        MANIFEST: MANIFEST_SHA,
        FONT: "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    }
    for path, h in pins.items():
        validate(path, h)
    meta = read(RES)
    for n, k in (
        ("sources.zip", "source_archive_sha256"),
        ("sources.jsonl", "source_roster_sha256"),
    ):
        validate(split.PUBLIC / n, meta[k])
    manifest = read(MANIFEST)
    descriptors = [manifest["config"], *manifest["layers"]]
    for h in {x["digest"].removeprefix("sha256:") for x in descriptors}:
        validate(STORE / "blobs" / ("sha256-" + h), h)
    selected = {r["id"]: r for r in meta["panel"]}
    readings = read(PROJECTION)
    sources = []
    with ZipFile(split.PUBLIC / "sources.zip") as z:
        for line in (split.PUBLIC / "sources.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            if r["id"] not in selected:
                continue
            if r != selected[r["id"]]:
                raise ValueError("Source metadata mismatch")
            h = r["png_sha256"]
            if (
                sha256(z.read(r["member"])).hexdigest() != h
                or readings[r["id"]]["png_sha256"] != h
            ):
                raise ValueError("Native/source transcription mismatch")
            sources.append(dict(**r, zh=readings[r["id"]]["zh"]))
    if len(readings) != 32 or Counter(r["domain"] for r in sources) != {
        "tatoeba": 16,
        "kaikki": 16,
    }:
        raise ValueError("Unexpected panel")
    p = dict(
        protocol_sha256=H(PROTOCOL),
        code_sha256=H(Path(__file__)),
        student_freeze_sha256=SEAL,
        reservation_sha256=H(RES),
        projection_sha256=H(PROJECTION),
        partition_sha256=H(split.RECEIPT),
        source_archive_sha256=meta["source_archive_sha256"],
        model=TAG,
        manifest_sha256=MANIFEST_SHA,
        layers=descriptors,
        binary_sha256=H(OLLAMA),
        font_sha256=H(FONT),
        prompt=PROMPT,
        options=OPTIONS,
        sources=sources,
    )
    save(PUBLIC / "plan.json", dump(p))
    return sources


@contextmanager
def server():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("GPU0 must be exclusively visible")
    marker = ROOT / "artifacts/e66b_like_text/visual_priority.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    private = marker.with_suffix(f".{os.getpid()}.tmp")
    private.write_bytes(
        dump(dict(pid=os.getpid(), reason="Local native/typed translation comparison"))
    )
    try:
        os.link(private, marker)
        with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                addr = f"127.0.0.1:{sock.getsockname()[1]}"
            env = dict(
                os.environ,
                OLLAMA_HOST=addr,
                OLLAMA_MODELS=str(STORE),
                OLLAMA_NO_CLOUD="1",
                OLLAMA_NUM_PARALLEL="1",
                OLLAMA_MAX_LOADED_MODELS="1",
            )
            with (WORK / "ollama.log").open("ab") as log:
                proc = subprocess.Popen(
                    [str(OLLAMA), "serve"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    url = "http://" + addr
                    for _ in range(100):
                        if proc.poll() is not None:
                            raise RuntimeError("Private server exited")
                        try:
                            v = requests.get(url + "/api/version", timeout=1)
                            if v.ok:
                                break
                        except requests.RequestException:
                            pass
                        sleep(0.2)
                    else:
                        raise RuntimeError("Private server unavailable")
                    tags = requests.get(url + "/api/tags", timeout=10).json()["models"]
                    if not any(
                        r["name"] == TAG and r["digest"] == MANIFEST_SHA for r in tags
                    ):
                        raise RuntimeError("Server cannot resolve pinned model")
                    yield url, v.json()["version"], proc.pid
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
    finally:
        if marker.exists() and marker.samefile(private):
            marker.unlink()
        private.unlink(missing_ok=True)


def render(text):
    if not text:
        return png(Image.new("L", (1, 32), 255))
    font = ImageFont.truetype(str(FONT), 22, index=2)
    lines = []
    for segment in text.split("\n"):
        lines.extend(
            textwrap.wrap(
                segment, width=64, replace_whitespace=False, drop_whitespace=False
            )
            or [""]
        )
    width = max(32, math_ceil(max(font.getlength(line) for line in lines)) + 12)
    image = Image.new("L", (width, 32 * len(lines) + 8), 255)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((5, 32 * i + 2), line, font=font, fill=0)
    return png(image)


def math_ceil(x):
    return int(np.ceil(x))


def collect():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = plan()
        if (PUBLIC / "freeze.json").exists():
            verify()
            return
        calls = []
        for i, r in enumerate(sources):
            for arm in ARMS if i % 2 == 0 else reversed(ARMS):
                calls.append((i, r, arm))
        binding = H(PUBLIC / "plan.json")
        with server() as (url, version, pid), ZipFile(
            split.PUBLIC / "sources.zip"
        ) as z:
            for pos, (i, row, arm) in enumerate(calls):
                folder = WORK / f"{pos:02d}"
                folder.mkdir(exist_ok=True)
                req = dict(
                    plan_sha256=binding, source_index=i, source_id=row["id"], arm=arm
                )
                if (folder / "request.json").exists():
                    if read(folder / "request.json") != req:
                        raise ValueError("Changed partial request")
                    if not (folder / "record.json").exists():
                        save(
                            folder / "record.json",
                            dump(
                                dict(
                                    status="interrupted",
                                    http=None,
                                    seconds=None,
                                    text="",
                                    done_reason=None,
                                    token_counts={},
                                    durations={},
                                )
                            ),
                        )
                    continue
                msg = dict(role="user", content=row["zh"] if arm == "typed" else "")
                if arm == "pictured":
                    msg["images"] = [base64.b64encode(z.read(row["member"])).decode()]
                payload = dict(
                    model=TAG,
                    stream=False,
                    keep_alive="15m",
                    options=OPTIONS,
                    messages=[dict(role="system", content=PROMPT), msg],
                )
                save(folder / "request.json", dump(req))
                start = monotonic()
                raw = b""
                http = None
                reply = {}
                status = "ok"
                error = None
                try:
                    response = requests.post(
                        url + "/api/chat", json=payload, timeout=(10, 180)
                    )
                    raw = response.content
                    http = response.status_code
                    response.raise_for_status()
                    reply = json.loads(raw)
                    if not isinstance(reply["message"]["content"], str):
                        raise ValueError("Missing response content")
                    if not reply.get("done"):
                        status = "incomplete"
                except (requests.RequestException, ValueError, KeyError) as exc:
                    status = "error"
                    error = str(exc)
                record = dict(
                    status=status,
                    http=http,
                    seconds=monotonic() - start,
                    error=error,
                    text=reply.get("message", {}).get("content", ""),
                    done_reason=reply.get("done_reason"),
                    token_counts={
                        k: reply.get(k) for k in ("prompt_eval_count", "eval_count")
                    },
                    durations={
                        k: reply.get(k)
                        for k in (
                            "total_duration",
                            "load_duration",
                            "prompt_eval_duration",
                            "eval_duration",
                        )
                    },
                    server_version=version,
                )
                save(folder / "http.bin", raw)
                save(folder / "record.json", dump(record))
                print(
                    pos + 1, len(calls), arm, status, record["done_reason"], flush=True
                )
                if pos == 0 and status == "error":
                    raise RuntimeError(
                        "First request failed; inspect exact captured HTTP bytes before continuing"
                    )
            resident = requests.get(url + "/api/ps", timeout=10).json()["models"]
            if not any(
                m["digest"] == MANIFEST_SHA and m["size_vram"] > 0 for m in resident
            ):
                raise RuntimeError("Pinned model did not occupy GPU")
            service = dict(pid=pid, version=version, resident=resident)
        records = []
        pixels = {}
        with TemporaryDirectory(dir=WORK) as tmp, ZipFile(
            split.PUBLIC / "sources.zip"
        ) as z:
            stage = Path(tmp)
            with ZipFile(stage / "raw.zip", "w") as out:
                for pos, (i, source, arm) in enumerate(calls):
                    folder = WORK / f"{pos:02d}"
                    rec = read(folder / "record.json")
                    native = z.read(source["member"])
                    pixels[source["png_sha256"]] = native
                    answer = render(rec["text"])
                    h = sha256(answer).hexdigest()
                    pixels[h] = answer
                    raw = (
                        (folder / "http.bin").read_bytes()
                        if (folder / "http.bin").exists()
                        else b""
                    )
                    prefix = f"{i:02d}/{arm}"
                    put(out, prefix + ".utf8", rec["text"].encode())
                    put(out, prefix + ".http", raw)
                    records.append(
                        dict(
                            **rec,
                            id=source["id"],
                            domain=source["domain"],
                            arm=arm,
                            source_index=i,
                            source_png=source["png_sha256"],
                            answer_png=h,
                            raw_prefix=prefix,
                            http_sha256=sha256(raw).hexdigest(),
                        )
                    )
            with ZipFile(stage / "pixels.zip", "w") as out:
                for h, raw in sorted(pixels.items()):
                    put(out, h + ".png", raw)
            (stage / "outputs.json").write_bytes(dump(records))
            for n in ("raw.zip", "pixels.zip", "outputs.json"):
                save(PUBLIC / n, (stage / n).read_bytes())
        save(
            PUBLIC / "freeze.json",
            dump(
                dict(
                    plan_sha256=binding,
                    files={
                        n: H(PUBLIC / n)
                        for n in ("outputs.json", "raw.zip", "pixels.zip")
                    },
                    requests=64,
                    service=service,
                )
            ),
        )
        verify()


def verify():
    freeze = read(PUBLIC / "freeze.json")
    validate(PUBLIC / "plan.json", freeze["plan_sha256"])
    for n, h in freeze["files"].items():
        validate(PUBLIC / n, h)
    sources = read(PUBLIC / "plan.json")["sources"]
    rows = read(PUBLIC / "outputs.json")
    if len(rows) != 64 or {(r["id"], r["arm"]) for r in rows} != {
        (r["id"], a) for r in sources for a in ARMS
    }:
        raise ValueError("Release is incomplete")
    with ZipFile(PUBLIC / "raw.zip") as archive, ZipFile(
        PUBLIC / "pixels.zip"
    ) as z, ZipFile(split.PUBLIC / "sources.zip") as original:
        for r in rows:
            s = sources[r["source_index"]]
            src = z.read(r["source_png"] + ".png")
            out = z.read(r["answer_png"] + ".png")
            raw = archive.read(r["raw_prefix"] + ".http")
            if (
                s["id"] != r["id"]
                or s["domain"] != r["domain"]
                or src != original.read(s["member"])
            ):
                raise ValueError("Source join differs")
            if (
                sha256(out).hexdigest() != r["answer_png"]
                or render(r["text"]) != out
                or sha256(raw).hexdigest() != r["http_sha256"]
            ):
                raise ValueError("Original/rendered response differs")
            if archive.read(r["raw_prefix"] + ".utf8") != r["text"].encode() or (
                r["status"] == "ok"
                and json.loads(raw)["message"]["content"] != r["text"]
            ):
                raise ValueError("Original response text differs")
    return rows


def packet():
    rows = verify()
    src = {r["id"]: r for r in read(PUBLIC / "plan.json")["sources"]}
    path = WORK / "blind"
    key = WORK / "keys.json"
    if key.exists():
        validate(path / "packet.json", read(key)["packet_sha256"])
        return
    group = defaultdict(list)
    for r in rows:
        group[r["id"], r["answer_png"]].append(r)
    seed = secrets.token_bytes(32)
    cards = []
    mapping = {}
    pngs = set()
    for (source, h), rr in group.items():
        if len({r["text"] for r in rr}) > 1:
            raise ValueError("Distinct readings rendered identically")
        i = sha256(seed + source.encode() + h.encode()).hexdigest()[:20]
        s = src[source]
        cards.append(
            dict(
                id=i,
                source=s["zh"],
                source_png=s["png_sha256"],
                answer=rr[0]["text"],
                answer_png=h,
            )
        )
        mapping[i] = dict(source_id=source, arms=[r["arm"] for r in rr])
        pngs.update((h, s["png_sha256"]))
    cards.sort(key=lambda c: c["id"])
    buf = BytesIO()
    with ZipFile(buf, "w") as out, ZipFile(PUBLIC / "pixels.zip") as z:
        for h in sorted(pngs):
            put(out, h + ".png", z.read(h + ".png"))
    save(path / "images.zip", buf.getvalue())
    save(
        path / "packet.json",
        dump(dict(rubric=RUBRIC, cards=cards, images_sha256=H(path / "images.zip"))),
    )
    save(
        key,
        dump(
            dict(
                freeze_sha256=H(PUBLIC / "freeze.json"),
                packet_sha256=H(path / "packet.json"),
                mapping=mapping,
            )
        ),
    )


def join(ballot_sha):
    rows = verify()
    p = WORK / "blind"
    key = read(WORK / "keys.json")
    validate(p / "packet.json", key["packet_sha256"])
    packet = read(p / "packet.json")
    validate(p / "images.zip", packet["images_sha256"])
    validate(p / "ballot.json", ballot_sha)
    b = read(p / "ballot.json")
    votes = {v["id"]: v for v in b["votes"]}
    cards = {c["id"]: c for c in packet["cards"]}
    if (
        not b["reviewer"]
        or not b["familiarity"]
        or b["packet_sha256"] != key["packet_sha256"]
        or set(votes) != set(cards)
        or len(votes) != len(b["votes"])
    ):
        raise ValueError("Incomplete or differently bound ballot")
    mapped = {}
    for i, v in votes.items():
        c = cards[i]
        m = key["mapping"][i]
        if (
            not v["reason"].strip()
            or not v["sense_zh"].strip()
            or not v["cue"]
            or v["cue"] not in c["source"]
        ):
            raise ValueError("Missing case-specific reason/source cue")
        for name, allowed in {
            "fidelity": {"supported", "possible", "incompatible", "unreadable"},
            **{
                k: {"yes", "no"}
                for k in ("grammatical", "complete", "specific", "partial", "ambiguous")
            },
            **{k: {"yes", "no", "indeterminate"} for k in ("omission", "unsupported")},
        }.items():
            if v[name] not in allowed:
                raise ValueError(f"Unknown grade {name}")
        for a in m["arms"]:
            mapped[m["source_id"], a] = (v, i)
    out = []
    for r in rows:
        v, i = mapped[r["id"], r["arm"]]
        natural = r["status"] == "ok" and r["done_reason"] == "stop"
        whole = bool(r["text"].strip()) and natural and visible(v)
        out.append(
            dict(
                **r,
                vote=i,
                visible=visible(v),
                whole=whole,
                partial=v["partial"] == "yes",
                natural=natural,
            )
        )
    arms = {
        a: sorted((r for r in out if r["arm"] == a), key=lambda r: r["source_index"])
        for a in ARMS
    }
    ds = np.array([r["domain"] for r in arms["pictured"]])
    rng = np.random.default_rng(20261205)
    draws = {d: rng.integers(0, 16, size=(10000, 16)) for d in DOMAINS}
    contrast = rate_pairs(*([r["whole"] for r in arms[a]] for a in ARMS), ds, draws)
    counts = {}
    examples = {}
    spec = BytesIO()
    with ZipFile(PUBLIC / "pixels.zip") as z, ZipFile(spec, "w") as ex:
        for a, rr in arms.items():
            counts[a] = {}
            for d in ("all", *DOMAINS):
                subset = [r for r in rr if d == "all" or r["domain"] == d]
                counts[a][d] = dict(
                    n=len(subset),
                    **{
                        k: sum(r[k] for r in subset)
                        for k in ("whole", "visible", "partial", "natural")
                    },
                    statuses=dict(Counter(r["status"] for r in subset)),
                    stops=dict(Counter(str(r["done_reason"]) for r in subset)),
                )
            for label, value in (("first_success", True), ("first_failure", False)):
                r = next((r for r in rr if r["whole"] == value), None)
                folder = a + "_" + label
                examples[folder] = r["id"] if r else None
                if r:
                    put(ex, folder + "/source.png", z.read(r["source_png"] + ".png"))
                    put(ex, folder + "/answer.png", z.read(r["answer_png"] + ".png"))
                    put(ex, folder + "/answer.utf8", r["text"].encode())
                    put(
                        ex,
                        folder + "/case.json",
                        dump(dict(record=r, vote=votes[r["vote"]])),
                    )
    for name, raw in (
        ("ballot.json", (p / "ballot.json").read_bytes()),
        ("packet.json", (p / "packet.json").read_bytes()),
        ("images.zip", (p / "images.zip").read_bytes()),
        ("mapping.json", dump(key)),
        ("joined.json", dump(out)),
        ("specimens.zip", spec.getvalue()),
    ):
        save(PUBLIC / "reading" / name, raw)
    result = dict(
        freeze_sha256=H(PUBLIC / "freeze.json"),
        ballot_sha256=ballot_sha,
        familiarity=b["familiarity"],
        distinct_cards=len(votes),
        arms=counts,
        paired=contrast,
        examples=examples,
        files={f.name: H(f) for f in (PUBLIC / "reading").iterdir()},
    )
    save(PUBLIC / "result.json", dump(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("run", "verify", "pack", "join"))
    cli.add_argument("--ballot-sha256")
    a = cli.parse_args()
    if a.operation == "run":
        collect()
    elif a.operation == "verify":
        verify()
    elif a.operation == "pack":
        packet()
    else:
        join(a.ballot_sha256)
