"""Translate a native Egyptian sign PNG with optional ordered German dictionary cues."""

import argparse
import base64
from contextlib import contextmanager
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/tla_contextual_reader"
FIT_SHA = "7e435e4be1ff6fb000996fbe4e3bcdd15ff540f5ed1e95d86afc6d71127bc1fb"
TAG = "qwen3-vl:8b-instruct-q4_K_M"
MANIFEST_SHA = "0533d74300e4f9bc367d675d4e64ffd073d50ff16a2b4096cc2e8a1cf8c96319"
OLLAMA_SHA = "a094ad449d3cc4352af89802cf1fc076c6fdd15a5e0f0bbe37f2f1563b0e1882"
FONT_SHA = "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"
COLLECTOR_SHA = "b3ac638a3f4a7378cf39a898e0b7b62d6a1547e5fc7b98ecb7fe0069f21ae9d2"
SYSTEM = (
    "Übersetze den abgebildeten altägyptischen Satz vollständig ins Deutsche. "
    "Die nummerierten Wörterbuchangaben sind mögliche Lesungen. Prüfe sie am Bild. "
    "Gib ausschließlich die deutsche Übersetzung aus."
)
PREFIX = (
    "Wörterbuchangaben in Bildreihenfolge (Wortposition, mögliche deutsche Lesungen)\n"
)
OPTIONS = dict(
    temperature=0, seed=20261212, num_ctx=32768, num_predict=128, num_thread=2
)
PROTOCOL = ROOT / "references/tla_glossary_writer_protocol.md"
ARMS = ("context", "focal", "exchanged", "none")


def compact(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def immutable(path, raw):
    """Publish complete bytes once, allowing replay of an identical file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, f"Existing bytes disagree: {path}")
        return
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def validate_cues(cues):
    require(
        isinstance(cues, list), "Expected a list of ordered position and wording pairs"
    )
    last = 0
    for item in cues:
        require(isinstance(item, list) and len(item) == 2, "Invalid cue entry")
        position, words = item
        require(
            isinstance(position, int)
            and not isinstance(position, bool)
            and position > last,
            "Positions must increase from one",
        )
        require(
            isinstance(words, list)
            and words
            and all(isinstance(w, str) and w.strip() for w in words),
            "Expected a nonempty list of German wording",
        )
        last = position


def payload(png, cues):
    validate_cues(cues)
    with Image.open(BytesIO(png)) as im:
        require(
            im.format == "PNG"
            and im.mode == "L"
            and im.height == 32
            and im.width % 32 == 0,
            "Expected a native 32-high grayscale sign strip",
        )
        im.load()
    return compact(
        dict(
            model=TAG,
            stream=False,
            keep_alive="15m",
            options=OPTIONS,
            messages=[
                dict(role="system", content=SYSTEM),
                dict(
                    role="user",
                    content=PREFIX + compact(cues).decode(),
                    images=[base64.b64encode(png).decode("ascii")],
                ),
            ],
        )
    )


def source_cues(png, mode):
    from ilm.tla_contextual_reader import Reader
    from scripts.tla_lexical_cues import project

    require(file_hash(MODEL / "fit.json") == FIT_SHA, "Changed lexical reader")
    return project(Reader.load(MODEL), png, mode=mode)


def runtime():
    """Reuse the previous locked private-server collector in a separate module instance."""
    path = ROOT / "scripts/compare_qwen_fresh_translation.py"
    require(file_hash(path) == COLLECTOR_SHA, "Changed private-server collector")
    spec = spec_from_file_location("tla_glossary_private_runtime", path)
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def software(core):
    q = core.previous
    require(q.TAG == TAG and q.MANIFEST_SHA == MANIFEST_SHA, "Unexpected Qwen model")
    for path, expected in (
        (q.OLLAMA, OLLAMA_SHA),
        (q.MANIFEST, MANIFEST_SHA),
        (q.FONT, FONT_SHA),
    ):
        require(file_hash(path) == expected, f"Changed local asset: {path}")
    require(
        file_hash(Path(q.__file__))
        == "88affe193f11e2c17bc53223b217b8128d795e4efd10ad25223b7c254a76dd2f",
        "Changed registered display renderer",
    )
    manifest = json.loads(q.MANIFEST.read_bytes())
    for layer in [manifest["config"], *manifest["layers"]]:
        h = layer["digest"].removeprefix("sha256:")
        path = q.STORE / "blobs" / ("sha256-" + h)
        require(
            file_hash(path) == h and path.stat().st_size == layer["size"],
            "Corrupt local model layer",
        )
    return dict(
        tag=TAG,
        manifest_sha256=MANIFEST_SHA,
        manifest=manifest,
        binary_sha256=OLLAMA_SHA,
        font_sha256=FONT_SHA,
        collector_sha256=COLLECTOR_SHA,
        renderer_sha256=file_hash(Path(q.__file__)),
    )


@contextmanager
def private_server(core, work):
    work.mkdir(exist_ok=True, parents=True)
    core.WORK = work
    with core.server() as pair:
        yield pair


def collect(folder, url, body, *, post=requests.post):
    """Mark an attempt before sending; record genuine failures without retrying."""
    attempted = folder / "attempt.json"
    result = folder / "wire.json.gz"
    immutable(folder / "request.json", body)
    marker = compact({"request_sha256": digest(body)})
    if attempted.exists():
        require(attempted.read_bytes() == marker, "Changed attempted request")
        if result.exists():
            with gzip.open(result, "rb") as f:
                return json.load(f)
        record = dict(
            status="interrupted",
            http=None,
            seconds=None,
            error="attempt_marked_without_response",
            body64="",
        )
    else:
        immutable(attempted, marker)
        start = monotonic()
        http = None
        raw = bytearray()
        error = None
        status = "error"
        try:
            with post(
                url + "/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                timeout=(10, 180),
                allow_redirects=False,
                stream=True,
            ) as response:
                http = response.status_code
                for chunk in response.iter_content(65536):
                    raw.extend(chunk)
                require(http == 200, f"HTTP {http}")
                parsed = json.loads(raw)
                require(
                    isinstance(parsed, dict)
                    and isinstance(parsed.get("message"), dict)
                    and isinstance(parsed["message"].get("content"), str),
                    "Invalid response",
                )
                status = "ok" if parsed.get("done") is True else "incomplete"
        except (requests.RequestException, ValueError) as exc:
            error = str(exc)
        record = dict(
            status=status,
            http=http,
            seconds=monotonic() - start,
            error=error,
            body64=base64.b64encode(raw).decode("ascii"),
        )
    immutable(result, gzip.compress(compact(record), mtime=0))
    return record


def output(record, core):
    raw = base64.b64decode(record["body64"], validate=True)
    fields = core.raw_fields(raw)
    text = fields["text"].encode()
    stop = (
        {"stop": "eos", "length": "cap"}.get(fields["done_reason"], "failed")
        if record["status"] == "ok"
        else "failed"
    )
    image = core.previous.render(fields["text"])
    info = dict(
        status=record["status"],
        http=record["http"],
        seconds=record["seconds"],
        error=record["error"],
        stop=stop,
        **fields,
        png=digest(image),
        http_sha256=digest(raw),
        utf8_sha256=digest(text),
    )
    return info, raw, text, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cues",
        type=Path,
        help="JSON list of [one-based word position, German wordings]",
    )
    group.add_argument("--reader-mode", choices=("context", "focal"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Save request without starting a server",
    )
    args = parser.parse_args()
    png = args.source.read_bytes()
    cues = (
        source_cues(png, args.reader_mode)
        if args.reader_mode
        else json.loads(args.cues.read_bytes())
        if args.cues
        else []
    )
    body = payload(png, cues)
    dest = args.out_dir
    immutable(dest / "request.json", body)
    immutable(dest / "source.png", png)
    immutable(dest / "cues.json", compact(cues))
    if args.plan_only:
        return
    core = runtime()
    assets = software(core)
    if (dest / "attempt.json").exists():
        wire = collect(dest, None, body)
    else:
        with private_server(core, dest / "service") as (url, version):
            immutable(dest / "runtime.json", compact(dict(version=version, **assets)))
            wire = collect(dest, url, body)
    info, raw, text, image = output(wire, core)
    for name, content in (
        ("response.http", raw),
        ("answer.utf8", text),
        ("answer.png", image),
        ("result.json", compact(dict(request_sha256=digest(body), **info))),
    ):
        immutable(dest / name, content)
    print(info["stop"], str(dest / "answer.png"))
    if info["stop"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
