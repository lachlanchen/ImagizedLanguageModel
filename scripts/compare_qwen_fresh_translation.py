"""Collect, authenticate and separately assess one pictured Qwen call per reserved source."""

import argparse
import base64
from collections import Counter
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
from time import monotonic, sleep
from zipfile import ZipFile

import requests

from scripts import compare_qwen_pictured_translation as previous
from scripts.etym import fresh_translation_sources as data

H, read, dump, save, validate = (
    previous.H,
    previous.read,
    previous.dump,
    previous.save,
    previous.validate,
)
ROOT = previous.ROOT
BASE = ROOT / "references/evidence"
PUBLIC = BASE / "qwen_fresh_translation"
WORK = ROOT / "artifacts/qwen_fresh_translation"
BLIND = WORK / "blind"
PROTOCOL = ROOT / "references/qwen_fresh_translation_protocol.md"
RES = BASE / "visual_ordered_translation_assessment/reservation.json"
PRIMARY = BASE / "visual_ordered_translation/freeze.json"
RES_SHA = "58d6e797c216c76172af24411de8aaf48cc5e5ca92326b184efb35ac2556946c"
PREP_SHA = "1e572e53d6aa9f6fe81eea322ddf8ac8c2b42fde0c22dd5394f0bed019d526ac"
PROTOCOL_SHA = "0313992249388814a6caed788c57003a1b4193cbfaf0633324669c1b19e69960"


def ensure(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def sources():
    validate(PROTOCOL, PROTOCOL_SHA)
    validate(RES, RES_SHA)
    validate(data.RECEIPT, PREP_SHA)
    reservation = read(RES)
    for name, key in (
        ("sources.jsonl", "roster_sha256"),
        ("sources.zip", "archive_sha256"),
    ):
        validate(data.PUBLIC / name, reservation[key])
    wanted = {r["id"]: r for r in reservation["panel"]}
    selected = []
    for r in data.inputs():
        if r.id in wanted:
            ensure(
                wanted[r.id]
                == dict(
                    id=r.id,
                    component=r.component,
                    domain=r.domain,
                    png_sha256=sha256(r.png).hexdigest(),
                ),
                "Reserved source differs",
            )
            selected.append(r)
    ensure(
        len(wanted) == len(selected) == len({r.component for r in selected}) == 32,
        "Incomplete source panel",
    )
    return selected


@contextmanager
def server():
    ensure(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Select GPU0 only")
    marker = ROOT / "artifacts/e66b_like_text/visual_priority.json"
    owner = WORK / f"owner-{os.getpid()}.json"
    save(
        owner,
        dump(dict(pid=os.getpid(), reason="External pictured translation evaluation")),
    )
    with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.link(owner, marker)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                addr = f"127.0.0.1:{sock.getsockname()[1]}"
            env = dict(
                os.environ,
                OLLAMA_HOST=addr,
                OLLAMA_MODELS=str(previous.STORE),
                OLLAMA_NO_CLOUD="1",
                OLLAMA_NUM_PARALLEL="1",
                OLLAMA_MAX_LOADED_MODELS="1",
            )
            with (WORK / "ollama.log").open("ab") as log:
                proc = subprocess.Popen(
                    [str(previous.OLLAMA), "serve"],
                    env=env,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    url = "http://" + addr
                    for _ in range(100):
                        ensure(proc.poll() is None, "Private server exited")
                        try:
                            ver = requests.get(url + "/api/version", timeout=1)
                            if ver.ok:
                                break
                        except requests.RequestException:
                            pass
                        sleep(0.2)
                    else:
                        raise RuntimeError("Private server unavailable")
                    tags = requests.get(url + "/api/tags", timeout=10).json()["models"]
                    ensure(
                        any(
                            m["name"] == previous.TAG
                            and m["digest"] == previous.MANIFEST_SHA
                            for m in tags
                        ),
                        "Unavailable pinned model",
                    )
                    yield url, ver.json()["version"]
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
        finally:
            if marker.exists() and marker.samefile(owner):
                marker.unlink()
            owner.unlink(missing_ok=True)


def request(source):
    return dict(
        model=previous.TAG,
        stream=False,
        keep_alive="15m",
        options=previous.OPTIONS,
        messages=[
            dict(role="system", content=previous.PROMPT),
            dict(
                role="user",
                content="",
                images=[base64.b64encode(source.png).decode("ascii")],
            ),
        ],
    )


def collect_one(source, folder, url, plan_sha):
    req = request(source)
    address = dict(
        plan_sha256=plan_sha,
        source=source.id,
        payload_sha256=sha256(dump(req)).hexdigest(),
    )
    if (folder / "request.json").exists():
        ensure(read(folder / "request.json") == address, "Changed request address")
        if (folder / "record.json").exists():
            return
        save(
            folder / "record.json",
            dump(dict(status="interrupted", http=None, seconds=None)),
        )
        return
    save(folder / "request.json", dump(address))
    start = monotonic()
    raw = b""
    http = None
    error = None
    try:
        resp = requests.post(url + "/api/chat", json=req, timeout=(10, 180))
        http, raw = resp.status_code, resp.content
        resp.raise_for_status()
        native = json.loads(raw)
        ensure(isinstance(native["message"]["content"], str), "Missing UTF-8 answer")
        status = "ok" if native.get("done") is True else "incomplete"
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        status, error = "error", str(e)
    save(folder / "http.bin", raw)
    save(
        folder / "record.json",
        dump(dict(status=status, http=http, seconds=monotonic() - start, error=error)),
    )


def raw_fields(raw):
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    msg = obj.get("message")
    value = msg.get("content") if isinstance(msg, dict) else None
    return dict(
        text=value if isinstance(value, str) else "",
        done_reason=obj.get("done_reason"),
        token_counts={k: obj.get(k) for k in ("prompt_eval_count", "eval_count")},
        durations={
            k: obj.get(k)
            for k in (
                "total_duration",
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
            )
        },
    )


def archive(items):
    out = BytesIO()
    with ZipFile(out, "w") as z:
        for name, raw in sorted(items.items()):
            previous.put(z, name, raw)
    return out.getvalue()


def run(primary_sha):
    validate(PRIMARY, primary_sha)
    ensure(
        RES_SHA in read(PRIMARY)["bindings"].values()
        and PREP_SHA in read(PRIMARY)["bindings"].values(),
        "Primary source binding differs",
    )
    selected = sources()
    validate(
        previous.OLLAMA,
        "a094ad449d3cc4352af89802cf1fc076c6fdd15a5e0f0bbe37f2f1563b0e1882",
    )
    validate(previous.MANIFEST, previous.MANIFEST_SHA)
    validate(
        previous.FONT,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    )
    manifest = read(previous.MANIFEST)
    for desc in [manifest["config"], *manifest["layers"]]:
        h = desc["digest"].removeprefix("sha256:")
        validate(previous.STORE / "blobs" / ("sha256-" + h), h)
    plan = dict(
        primary_sha256=primary_sha,
        protocol_sha256=PROTOCOL_SHA,
        reservation_sha256=RES_SHA,
        preparation_sha256=PREP_SHA,
        code_sha256=H(Path(__file__)),
        helpers_sha256=H(Path(previous.__file__)),
        tag=previous.TAG,
        manifest_sha256=previous.MANIFEST_SHA,
        manifest=manifest,
        binary_sha256=H(previous.OLLAMA),
        font_sha256=H(previous.FONT),
        prompt=previous.PROMPT,
        options=previous.OPTIONS,
        sources=[r.id for r in selected],
    )
    save(PUBLIC / "plan.json", dump(plan))
    binding = H(PUBLIC / "plan.json")
    if (PUBLIC / "freeze.json").exists():
        verify()
        return
    WORK.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with server() as (url, version):
        for i, r in enumerate(selected):
            collect_one(r, WORK / r.id, url, binding)
            status = read(WORK / r.id / "record.json")["status"]
            print(i + 1, r.id, status, flush=True)
            if (
                i == 0
                and status == "error"
                and not (WORK / "first_error_observed").exists()
            ):
                save(WORK / "first_error_observed", b"1")
                raise RuntimeError("Inspect preserved first error before proceeding")
        resident = requests.get(url + "/api/ps", timeout=10).json()["models"]
        ensure(
            any(
                m["digest"] == previous.MANIFEST_SHA and m["size_vram"] > 0
                for m in resident
            ),
            "GPU resident model unverified",
        )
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
        elapsed_server_seconds=monotonic() - started,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
    )
    rows, assets, bodies = [], {}, {}
    for r in selected:
        folder = WORK / r.id
        raw = (
            (folder / "http.bin").read_bytes()
            if (folder / "http.bin").exists()
            else b""
        )
        fields = raw_fields(raw)
        text = fields["text"].encode()
        rendered = previous.render(fields["text"])
        answer = sha256(rendered).hexdigest()
        src = sha256(r.png).hexdigest()
        rows.append(
            dict(
                id=r.id,
                source_png=src,
                answer_png=answer,
                http_sha256=sha256(raw).hexdigest(),
                utf8_sha256=sha256(text).hexdigest(),
                **read(folder / "record.json"),
                **fields,
            )
        )
        assets[src + ".png"] = r.png
        assets[answer + ".png"] = rendered
        bodies[r.id + ".http"] = raw
        bodies[r.id + ".utf8"] = text
    for name, raw in (
        ("outputs.json", dump(rows)),
        ("pixels.zip", archive(assets)),
        ("raw.zip", archive(bodies)),
    ):
        save(PUBLIC / name, raw)
    save(
        PUBLIC / "freeze.json",
        dump(
            dict(
                files={
                    n: H(PUBLIC / n)
                    for n in ("outputs.json", "pixels.zip", "raw.zip", "plan.json")
                },
                requests=len(rows),
                resources=resources,
                server_version=version,
                resident=resident,
            )
        ),
    )
    verify()


def verify():
    freeze = read(PUBLIC / "freeze.json")
    for name in ("outputs.json", "pixels.zip", "raw.zip", "plan.json"):
        validate(PUBLIC / name, freeze["files"][name])
    rows = read(PUBLIC / "outputs.json")
    selected = sources()
    ensure(
        [r.id for r in selected]
        == [r["id"] for r in rows]
        == read(PUBLIC / "plan.json")["sources"],
        "Wrong source/order",
    )
    with ZipFile(PUBLIC / "pixels.zip") as p, ZipFile(PUBLIC / "raw.zip") as z:
        for r, s in zip(rows, selected):
            t = z.read(s.id + ".utf8")
            raw = z.read(s.id + ".http")
            ans = previous.render(t.decode())
            ensure(
                raw_fields(raw)["text"].encode() == t == r["text"].encode()
                and all(r[k] == v for k, v in raw_fields(raw).items()),
                "Raw answer differs",
            )
            for payload, h in (
                (t, r["utf8_sha256"]),
                (raw, r["http_sha256"]),
                (ans, r["answer_png"]),
                (s.png, r["source_png"]),
            ):
                ensure(sha256(payload).hexdigest() == h, "Changed asset")
            ensure(
                p.read(r["answer_png"] + ".png") == ans
                and p.read(r["source_png"] + ".png") == s.png,
                "Changed original/rendering",
            )
    return rows


def pack(primary_ballot_sha, primary_ballot_path):
    validate(primary_ballot_path, primary_ballot_sha)
    rows = verify()
    mapping = {}
    cards = []
    key_path = WORK / "mapping.json"
    if key_path.exists():
        key = read(key_path)
        validate(BLIND / "packet.json", key["packet_sha256"])
        validate(BLIND / "images.zip", read(BLIND / "packet.json")["images_sha256"])
        ensure(
            key["primary_ballot_sha256"] == primary_ballot_sha
            and key["freeze_sha256"] == H(PUBLIC / "freeze.json"),
            "Ballot/freeze differs",
        )
        return
    for s, r in zip(sources(), rows):
        ident = secrets.token_hex(16)
        mapping[ident] = s.id
        cards.append(
            dict(
                id=ident,
                source=s.source_text,
                source_png=r["source_png"],
                answer=r["text"],
                answer_png=r["answer_png"],
            )
        )
    cards.sort(key=lambda c: c["id"])
    save(BLIND / "images.zip", (PUBLIC / "pixels.zip").read_bytes())
    save(
        BLIND / "packet.json",
        dump(
            dict(
                rubric=previous.RUBRIC,
                cards=cards,
                images_sha256=H(BLIND / "images.zip"),
            )
        ),
    )
    save(
        key_path,
        dump(
            dict(
                freeze_sha256=H(PUBLIC / "freeze.json"),
                primary_ballot_sha256=primary_ballot_sha,
                packet_sha256=H(BLIND / "packet.json"),
                mapping=mapping,
            )
        ),
    )


def join(ballot_sha):
    rows = verify()
    key = read(WORK / "mapping.json")
    validate(PUBLIC / "freeze.json", key["freeze_sha256"])
    validate(BLIND / "packet.json", key["packet_sha256"])
    p = read(BLIND / "packet.json")
    validate(BLIND / "images.zip", p["images_sha256"])
    validate(BLIND / "ballot.json", ballot_sha)
    b = read(BLIND / "ballot.json")
    ensure(
        b["packet_sha256"] == key["packet_sha256"]
        and b["reviewer"].strip()
        and b["familiarity"].strip(),
        "Unbound ballot",
    )
    votes = {v["id"]: v for v in b["votes"]}
    ensure(
        len(votes) == len(b["votes"]) == 32
        and set(votes) == set(key["mapping"]) == {c["id"] for c in p["cards"]},
        "Incomplete ballot",
    )
    by_source = {r["id"]: r for r in rows}
    results = {}
    for c in p["cards"]:
        v = votes[c["id"]]
        ensure(
            v["cue"]
            and v["cue"] in c["source"]
            and v["reason"].strip()
            and v["sense_zh"].strip(),
            "Incomplete source evidence",
        )
        for field, allowed in dict(
            fidelity=["supported", "possible", "incompatible", "unreadable"],
            **{
                k: ["yes", "no"]
                for k in ("grammatical", "complete", "specific", "partial", "ambiguous")
            },
            **{k: ["yes", "no", "indeterminate"] for k in ("omission", "unsupported")},
        ).items():
            ensure(v[field] in allowed, "Unknown vote for " + field)
        source = key["mapping"][c["id"]]
        r = by_source[source]
        ensure(
            r["answer_png"] == c["answer_png"]
            and r["source_png"] == c["source_png"]
            and r["text"] == c["answer"],
            "Card mismatch",
        )
        natural = r["status"] == "ok" and r["done_reason"] == "stop"
        whole = bool(r["text"].strip()) and previous.visible(v)
        results[source] = dict(
            id=source,
            vote=v["id"],
            visible=whole,
            whole=whole and natural,
            partial=v["partial"] == "yes",
            natural=natural,
            empty=not r["text"].strip(),
            cap=r["done_reason"] == "length",
            status=r["status"],
            stop=r["done_reason"],
        )
    joined = [results[r["id"]] for r in rows]
    save(PUBLIC / "joined.json", dump(joined))
    for name in ("packet.json", "ballot.json"):
        save(PUBLIC / "reading" / name, (BLIND / name).read_bytes())
    save(PUBLIC / "reading/mapping.json", dump(key))
    summary = dict(
        n=len(joined),
        counts={
            k: sum(r[k] for r in joined)
            for k in ("visible", "whole", "partial", "natural", "empty", "cap")
        },
        statuses=dict(Counter(r["status"] for r in joined)),
        stops=dict(Counter(str(r["stop"]) for r in joined)),
        first_success=next((r["id"] for r in joined if r["whole"]), None),
        first_failure=next((r["id"] for r in joined if not r["whole"]), None),
        freeze_sha256=key["freeze_sha256"],
        ballot_sha256=ballot_sha,
        packet_sha256=key["packet_sha256"],
        familiarity=b["familiarity"],
        files={
            n: H(PUBLIC / n)
            for n in (
                "joined.json",
                "reading/mapping.json",
                "reading/ballot.json",
                "reading/packet.json",
                "pixels.zip",
            )
        },
    )
    save(PUBLIC / "result.json", dump(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="op", required=True)
    sub.add_parser("run").add_argument("--primary-sha256", required=True)
    sub.add_parser("verify")
    pack_args = sub.add_parser("pack")
    pack_args.add_argument("--primary-ballot-sha256", required=True)
    pack_args.add_argument("--primary-ballot-path", type=Path, required=True)
    sub.add_parser("join").add_argument("--ballot-sha256", required=True)
    a = cli.parse_args()
    if a.op == "run":
        run(a.primary_sha256)
    elif a.op == "verify":
        verify()
    elif a.op == "pack":
        pack(a.primary_ballot_sha256, a.primary_ballot_path)
    else:
        join(a.ballot_sha256)
