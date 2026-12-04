import base64
from io import BytesIO
import json
import subprocess
import sys

from PIL import Image
import pytest
from scripts import write_tla_glossary as w


def strip():
    f = BytesIO()
    Image.new("L", (64, 32), 128).save(f, "PNG")
    return f.getvalue()


def test_payload_and_exchanged_positions():
    png = strip()
    a = json.loads(w.payload(png, [[9, ["älter", "Wort\n2"]]]))
    b = json.loads(w.payload(png, []))
    assert a["options"] == b["options"] and a["options"]["num_predict"] == 128
    assert a["messages"][0] == b["messages"][0]
    assert a["messages"][1]["content"] == w.PREFIX + '[[9,["älter","Wort\\n2"]]]'
    assert b["messages"][1]["content"] == w.PREFIX + "[]"
    assert base64.b64decode(a["messages"][1]["images"][0]) == png
    for bad in ([[True, ["x"]]], [[2, []]], [[2, ["a"]], [1, ["b"]]]):
        with pytest.raises(ValueError):
            w.payload(png, bad)


class Response:
    def __init__(self, status, raw):
        self.status_code = status
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def iter_content(self, n):
        yield self.raw


@pytest.mark.parametrize(
    "http,body,status",
    [
        (500, b"upstream", "error"),
        (200, b'{"done":true,"message":{"content":"OK"}}', "ok"),
        (200, b"[]", "error"),
        (200, b'{"done":false,"message":{"content":"Partial"}}', "incomplete"),
    ],
)
def test_exact_wire_and_no_retry(tmp_path, http, body, status):
    req = w.payload(strip(), [])
    calls = []

    def post(url, **kw):
        calls.append(kw["data"])
        return Response(http, body)

    r = w.collect(tmp_path, "http://127.0.0.1:1", req, post=post)
    assert r["status"] == status and base64.b64decode(r["body64"]) == body
    assert w.collect(tmp_path, None, req, post=post) == r and calls == [req]
    assert (tmp_path / "request.json").read_bytes() == req


def test_interrupted_and_immutable(tmp_path):
    req = w.payload(strip(), [])
    w.immutable(tmp_path / "attempt.json", w.compact({"request_sha256": w.digest(req)}))
    assert w.collect(tmp_path, None, req)["status"] == "interrupted"
    with pytest.raises(ValueError):
        w.collect(tmp_path, None, w.payload(strip(), [[1, ["another"]]]))


def test_single_cli_empty_and_cues(tmp_path):
    pic = tmp_path / "case.png"
    pic.write_bytes(strip())
    cues = tmp_path / "cues.json"
    cues.write_text('[[1,["Ä"]]]')
    for name, flags, selected in (
        ("empty", [], []),
        ("cue", ["--cues", str(cues)], [[1, ["Ä"]]]),
    ):
        d = tmp_path / name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_tla_glossary",
                "--source",
                str(pic),
                "--out-dir",
                str(d),
                "--plan-only",
                *flags,
            ],
            check=True,
        )
        assert (d / "request.json").read_bytes() == w.payload(strip(), selected)
        assert not (d / "attempt.json").exists()
