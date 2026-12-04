"""Read back all text-only requests, source/output pixels, stops and per-request costs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts import compare_qwen_pictured_translation as qwen
from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.write_tla_glossary import SYSTEM, PREFIX, OPTIONS, immutable

PUBLIC = data.PUBLIC.parent / "tla_phrase_relay"


def recount(pin):
    assert native.file_hash(PUBLIC / "freeze.json") == pin
    seal = json.loads((PUBLIC / "freeze.json").read_bytes())
    for name, h in seal["files"].items():
        assert native.file_hash(PUBLIC / name) == h
    plan = json.loads((PUBLIC / "plan.json").read_bytes())
    cost = json.loads((PUBLIC / "cost.json").read_bytes())
    cost_by_id = {r["id"]: r for r in cost["pairs"]}
    assert len(cost_by_id) == 48
    reports = {}
    http_seconds = reader_seconds = 0.0
    with ZipFile(PUBLIC / "requests.zip") as requests, ZipFile(
        PUBLIC / "raw.zip"
    ) as raw, TemporaryDirectory() as scratch:
        for split in data.SPLITS:
            prefix = "" if split == "dev" else "test_"
            counts = Counter()
            rows = json.loads((PUBLIC / (prefix + "emissions.json")).read_bytes())[
                "cases"
            ]
            with ZipFile(PUBLIC / (prefix + "pixels.zip")) as z:
                for i, (s, r, p) in enumerate(
                    zip(
                        data.panel_inputs(split),
                        rows,
                        plan["cases"][split],
                        strict=True,
                    )
                ):
                    assert r["id"] == s.id == p["id"] and r["component"] == s.component
                    assert (
                        s.png == z.read(r["source_png"] + ".png")
                        and native.H(s.png) == p["source_png"]
                    )
                    a = r["arms"]["relay"]
                    req = raw.read(a["request_member"])
                    assert native.H(req) == a[
                        "request_sha256"
                    ] and req == requests.read(p["request_member"])
                    body = json.loads(req)
                    assert (
                        body["options"] == OPTIONS
                        and body["model"] == seal["model"]["tag"]
                    )
                    assert body["messages"] == [
                        {"role": "system", "content": SYSTEM},
                        {
                            "role": "user",
                            "content": PREFIX + native.dump(p["cues"]).decode(),
                        },
                    ]
                    if i == 0:
                        runtime = Path(scratch) / split
                        source = Path(scratch) / (split + ".png")
                        source.write_bytes(s.png)
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "scripts.write_tla_cue_relay",
                                "translate",
                                "--source",
                                str(source),
                                "--out-dir",
                                str(runtime),
                                "--plan-only",
                            ],
                            cwd=data.ROOT,
                            check=True,
                        )
                        assert (
                            req == (runtime / "request.json").read_bytes()
                            and json.loads((runtime / "cues.json").read_bytes())
                            == p["cues"]
                        )
                    text = raw.read(a["utf8_member"])
                    wire = raw.read(a["http_member"])
                    assert (
                        native.H(wire) == a["http_sha256"]
                        and native.H(text) == a["utf8_sha256"]
                    )
                    assert text.decode() == a["text"] and qwen.render(
                        a["text"]
                    ) == z.read(a["png"] + ".png")
                    c = cost_by_id[r["id"]]
                    if a["status"] == "ok":
                        parsed = json.loads(wire)
                        assert (
                            parsed["message"]["content"] == a["text"]
                            and parsed["done"] is True
                            and a["http"] == 200
                        )
                        assert (
                            a["stop"]
                            == {"stop": "eos", "length": "cap"}[parsed["done_reason"]]
                        )
                        for field in (*a["durations"], *a["token_counts"]):
                            assert parsed.get(field) == c["relay"][field]
                    else:
                        assert a["stop"] == "failed"
                    assert (
                        a["seconds"] == c["relay"]["http_seconds"]
                        and len(req) == c["relay"]["request_bytes"]
                    )
                    delta = c["reader"]["seconds"]
                    assert c["warm_projection_plus_http_seconds"] == (
                        None if a["seconds"] is None else delta + a["seconds"]
                    )
                    http_seconds += a["seconds"] or 0
                    reader_seconds += delta
                    counts[a["stop"]] += 1
            reports[split] = dict(
                replayed=len(rows), fresh_request_cli=rows[0]["id"], stops=counts
            )
    assert len(requests.namelist()) == 48 and len(raw.namelist()) == 144
    out = data.PUBLIC / "relay_recount.json"
    immutable(
        out,
        (
            json.dumps(
                dict(
                    relay_sha256=pin,
                    code_sha256=native.file_hash(__file__),
                    splits=reports,
                    paired_http_seconds=http_seconds,
                    online_reader_seconds=reader_seconds,
                    pooled_warm_seconds=http_seconds + reader_seconds,
                ),
                indent=2,
            )
            + "\n"
        ).encode(),
    )
    print(native.file_hash(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--relay-sha256", required=True)
    recount(p.parse_args().relay_sha256)
