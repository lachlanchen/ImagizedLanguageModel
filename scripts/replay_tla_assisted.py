"""Replay both normal routing CLI paths using archived HTTP bytes for the teacher."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from zipfile import ZipFile

from scripts import compare_tla_qwen as comparator
from scripts.score_tla_routing import PUBLIC, QWEN, ROOT, SPLITS, data, pin, read_json
from scripts.etym.tla_translation_data import H

OUT = ROOT / "references/evidence/tla_translation_route_cli"


def replay(native_sha, teacher_sha):
    pin(PUBLIC, native_sha)
    pin(QWEN, teacher_sha)
    qrows = {
        (r["split"], r["id"]): r for r in read_json(QWEN / "responses.json")["cases"]
    }
    samples = {}
    with ZipFile(QWEN / "raw.zip") as bodies, ZipFile(QWEN / "pixels.zip") as images:
        for sp, pre in SPLITS.items():
            with ZipFile(PUBLIC / (pre + "pixels.zip")) as native:
                for c in read_json(PUBLIC / (pre + "emissions.json"))["cases"]:
                    branch = c["route"]["branch"]
                    q = qrows.get((sp, c["id"]))
                    if not q or branch in samples or q["stop"] == "failed":
                        continue
                    src = native.read(c["source"] + ".png")
                    if H(src) != q["source"] or H(src) != c["source"]:
                        raise ValueError("Source mismatch")
                    target = c["arms"]["learned"] if branch == "learned" else q
                    archive = native if branch == "learned" else images
                    samples[branch] = (
                        src,
                        archive.read(target["png"] + ".png"),
                        bodies.read(q["http_member"]),
                        c,
                        target,
                    )
    if set(samples) != {"learned", "qwen"}:
        raise ValueError("Two recorded paths required")
    observations = []
    with TemporaryDirectory() as d:
        tmp = Path(d)
        for branch, (src, answer, body, c, target) in samples.items():
            requested = []

            # The loopback service serves only the original response to this exact request.
            class RecordedResponse(BaseHTTPRequestHandler):
                def reply(self, obj):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(obj)

                def do_GET(self):
                    if self.path != "/api/tags":
                        self.send_error(404)
                        return
                    q = comparator.old.previous
                    self.reply(
                        json.dumps(
                            dict(models=[dict(name=q.TAG, digest=q.MANIFEST_SHA)])
                        ).encode()
                    )

                def do_POST(self):
                    request = json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    )
                    if self.path != "/api/chat" or request != comparator.payload(
                        SimpleNamespace(png=src)
                    ):
                        self.send_error(400)
                        return
                    requested.append(c["id"])
                    self.reply(body)

                def log_message(self, *args):
                    pass

            inp, out, tr = tmp / "source.png", tmp / "answer.png", tmp / "trace.json"
            inp.write_bytes(src)
            with HTTPServer(("127.0.0.1", 0), RecordedResponse) as http:
                worker = Thread(target=http.serve_forever, daemon=True)
                worker.start()
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "scripts.translate_tla_assisted",
                            "--source",
                            str(inp),
                            "--output",
                            str(out),
                            "--trace",
                            str(tr),
                            "--port",
                            str(http.server_port),
                        ],
                        check=True,
                    )
                finally:
                    http.shutdown()
                    worker.join()
            record = read_json(tr)
            if (
                out.read_bytes() != answer
                or record["stop"] != target["stop"]
                or record["route"] != c["route"]
                or len(requested) != int(branch == "qwen")
            ):
                raise ValueError("Deployment replay mismatch")
            observations.append(
                dict(
                    id=c["id"],
                    source=c["source"],
                    output=H(answer),
                    branch=branch,
                    stop=record["stop"],
                    recorded_http_calls=len(requested),
                )
            )
    return dict(
        native_sha256=native_sha,
        teacher_sha256=teacher_sha,
        cli_sha256=data.file_hash(ROOT / "scripts/translate_tla_assisted.py"),
        replay_sha256=data.file_hash(Path(__file__)),
        examples=observations,
        measured="Fresh CPU CLI and replayed HTTP. No new Qwen inference.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--teacher-sha256", required=True)
    a = p.parse_args()
    result = replay(a.native_sha256, a.teacher_sha256)
    OUT.mkdir(exist_ok=True)
    path = OUT / "receipt.json"
    raw = data.dump(result) + b"\n"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Different existing replay receipt")
    path.write_bytes(raw)
    print(data.file_hash(path))
