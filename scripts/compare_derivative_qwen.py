"""Run the registered free definition comparator, or reproduce its release offline."""

import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts import compare_seal_gloss_qwen as previous
from scripts import reserve_derivative_qwen as panel
from scripts.observe_derivative_board_energy import observe

data, wire = panel.data, panel.wire
PUBLIC, WORK = panel.PUBLIC, panel.WORK
REQUEST_SHA = "ef4362b4c6e9c9cac3c4594199bc06d5dc32bba4df986f160dd3c26f5c3ace57"


def material(native_sha):
    prep = {data.RECEIPT: data.PREPARATION_SHA256, data.RESERVATION: panel.RES_SHA}
    needed = {
        s + k for s in data.SPLITS for k in (".emissions.jsonl.gz", ".pixels.zip")
    }
    data.validate_release(data.NATIVE, native_sha, needed, prep)
    requests = data.read(PUBLIC / "requests.json", REQUEST_SHA)
    wire.require(
        data.sha(PUBLIC / "requests.zip") == requests["requests_sha256"],
        "Changed request archive",
    )
    with ZipFile(PUBLIC / "requests.zip") as bank:
        cases = requests["cases"]
        bodies = [bank.read(r["request_member"]) for r in cases]
    selected = data.read(data.RESERVATION, panel.RES_SHA)["cases"]
    for r, src, body in zip(
        cases, selected["dev"] + selected["test"], bodies, strict=True
    ):
        png = base64.b64decode(
            json.loads(body)["messages"][1]["images"][0], validate=True
        )
        wire.require(
            all(r[k] == src[k] for k in src)
            and wire.digest(body) == r["request_sha256"]
            and wire.digest(png) == src["source"]
            and body == panel.request(png),
            "Changed request",
        )
    pins = dict(requests["bindings"])
    for p in (
        *prep,
        data.NATIVE / "freeze.json",
        PUBLIC / "requests.json",
        PUBLIC / "requests.zip",
        Path(previous.__file__),
        Path(__file__).resolve(),
    ):
        pins[str(p.relative_to(data.ROOT))] = data.sha(p)
    for name, sha in pins.items():
        wire.require(data.sha(data.ROOT / name) == sha, "Changed binding " + name)
    return cases, bodies, pins


def collect(cases, bodies, core):
    cgroup = previous.service.cgroup()
    resources = WORK / "service.json"
    if resources.exists():
        return json.loads(resources.read_bytes())
    start = monotonic()
    software = wire.software(core)
    asset_seconds = monotonic() - start
    obs = []
    with observe(WORK / "board_energy.json"):
        before_server = monotonic()
        with wire.private_server(core, WORK / "runtime") as (url, version):
            ready = monotonic()
            for i, (r, body) in enumerate(zip(cases, bodies, strict=True), 1):
                rec = wire.collect(
                    WORK / f"{i:03d}", url, body, post=previous.post_once
                )
                obs.append(
                    dict(
                        id=r["id"],
                        seconds=monotonic() - before_server,
                        model_vram_bytes=previous.observation(url),
                    )
                )
                print(i, r["split"], rec["status"], flush=True)
        ended = monotonic()
    loaded = [r["seconds"] for r in obs if r["model_vram_bytes"]]
    result = dict(
        software=software,
        version=version,
        residency=obs,
        asset_verification_seconds=asset_seconds,
        server_seconds=ended - before_server,
        admission_to_server_exit_seconds=ended - start,
        launch_to_ready_seconds=ready - before_server,
        first_to_last_positive_observation_seconds=max(loaded) - min(loaded)
        if loaded
        else None,
        affinity=sorted(os.sched_getaffinity(0)),
        cgroup={
            k: (cgroup / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.peak",
                "memory.swap.max",
                "memory.swap.peak",
                "cpu.max",
                "cpu.stat",
            )
        },
    )
    wire.immutable(resources, wire.compact(result))
    return result


def display(text, core):
    try:
        shown = ink.normalized(text)
    except ValueError:
        return core.previous.render(text), "unicode_display", len(text)
    return ink.answer(shown), "native_ascii", len(shown)


def release(cases, bodies, pins, core, resources):
    pixels, raw, answers, costs = {}, {}, [], []
    for i, (r, body) in enumerate(zip(cases, bodies, strict=True), 1):
        folder = WORK / f"{i:03d}"
        wire.require((folder / "attempt.json").is_file(), "Missing wire attempt")
        info, http = previous.parse(wire.collect(folder, None, body), core)
        src = base64.b64decode(
            json.loads(body)["messages"][1]["images"][0], validate=True
        )
        png, renderer, length = display(info["text"], core)
        h = wire.digest(png)
        pixels[h + ".png"] = png
        pixels[r["source"] + ".png"] = src
        rid = f"{i:03d}"
        utf = info["text"].encode("utf8")
        row = dict(
            r,
            **info,
            png=h,
            length=length,
            renderer=renderer,
            utf8_member=rid + ".utf8",
            http_member=rid + ".http",
            http_sha256=wire.digest(http),
            utf8_sha256=wire.digest(utf),
        )
        raw.update(
            {
                row["request_member"]: body,
                row["utf8_member"]: utf,
                row["http_member"]: http,
            }
        )
        answers.append(row)
        costs.append(
            dict(
                id=r["id"],
                split=r["split"],
                stop=info["stop"],
                **{k: info[k] for k in previous.METRICS},
            )
        )
    for name, blob in (
        ("responses.json", wire.compact(dict(cases=answers))),
        ("pixels.zip", core.archive(pixels)),
        ("raw.zip", core.archive(raw)),
        (
            "cost.json",
            wire.compact(
                dict(
                    cases=costs,
                    all=previous.totals(costs),
                    excluding_first_request=previous.totals(costs[1:]),
                    resources=resources,
                )
            ),
        ),
    ):
        wire.immutable(PUBLIC / name, blob)
    files = {
        s: data.sha(PUBLIC / s)
        for s in ("responses.json", "pixels.zip", "raw.zip", "cost.json")
    }
    wire.immutable(
        PUBLIC / "freeze.json",
        wire.compact(
            dict(
                bindings=pins,
                files=files,
                cases=len(answers),
                credit="Morphology from English Wiktionary contributors via Kaikki, CC BY-SA 4.0. Base definitions from Princeton WordNet 3.0. See the linked data preparation and WordNet licence. Generated responses by Qwen3-VL.",
            )
        ),
    )
    return data.sha(PUBLIC / "freeze.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "verify"])
    p.add_argument("--native-sha", required=True)
    args = p.parse_args()
    cases, bodies, pins = material(args.native_sha)
    core = wire.runtime()
    if args.mode == "run":
        WORK.mkdir(exist_ok=True, parents=True)
        with (WORK / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            resources = collect(cases, bodies, core)
            pin = release(cases, bodies, pins, core, resources)
    else:
        wire.require((PUBLIC / "freeze.json").is_file(), "Comparator has not frozen")
        # Read the actual public wire returns and reproduce both optical displays.
        pin = data.sha(PUBLIC / "freeze.json")
        with ZipFile(PUBLIC / "raw.zip") as raw, ZipFile(
            PUBLIC / "pixels.zip"
        ) as images:
            answers = json.loads((PUBLIC / "responses.json").read_bytes())["cases"]
            for case, body, row in zip(cases, bodies, answers, strict=True):
                http = raw.read(row["http_member"])
                info, _ = previous.parse(
                    dict(
                        body64=base64.b64encode(http),
                        status=row["status"],
                        http=row["http_status"],
                        error=row["error"],
                        seconds=row["http_seconds"],
                    ),
                    core,
                )
                shown, renderer, length = display(info["text"], core)
                wire.require(
                    all(row[k] == v for k, v in (case | info).items())
                    and raw.read(row["request_member"]) == body
                    and images.read(row["png"] + ".png") == shown
                    and (row["renderer"], row["length"]) == (renderer, length),
                    "Wire replay differs",
                )
        meta = data.read(PUBLIC / "freeze.json", pin)
        wire.require(meta["bindings"] == pins, "Wrong release ancestry")
    data.authenticate(args.native_sha, pin)
    print(pin, flush=True)


if __name__ == "__main__":
    main()
