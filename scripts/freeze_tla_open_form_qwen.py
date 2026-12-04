"""Freeze and measure the two-image Qwen closed-list Egyptian lemma comparison."""

import argparse
import base64
from collections import Counter
import fcntl
import os
from pathlib import Path
import re
import string
import subprocess
from time import monotonic, process_time
from zipfile import ZipFile

import requests

from scripts import write_tla_glossary as wire
from scripts import write_tla_cue_relay as prior
from scripts import freeze_tla_glossary as runtime
from scripts import reserve_tla_open_form_qwen as reservation
from scripts.etym import tla_open_form_data as data
from scripts.etym import tla_translation_data as native

PUBLIC = reservation.PUBLIC
WORK = data.ROOT / "artifacts/tla_open_form_qwen"
SELECTED = PUBLIC / "reservation.json"
INDEPENDENT = data.RESERVATION.parent / "shortlist_reservation.json"
SELECTED_SHA = "6e643ad791cee2f020540bb51b552743c98542bd15243cdaa440f8b4835765cb"
SECOND_SHA = "7843e56f7b541ffdf79744d0c9ffb96779f339eeb706e258d6cabdf2598d062b"
SYSTEM = (
    "Identify the lemma of the indicated ancient Egyptian hieroglyphic word. "
    "The first picture is the complete line; the second picture is the focal word. "
    "Choose the most appropriate of the eight dictionary records for this word in this context. "
    "Reply with one uppercase letter from A to H only."
)
OPTIONS = wire.OPTIONS | {"num_predict": 16}
FILES = (
    "plan.json",
    "requests.zip",
    "dev.emissions.json",
    "test.emissions.json",
    "pixels.zip",
    "raw.zip",
    "cost.json",
)


def ranked_ids(pred):
    pairs = pred["marginals"]["lemma_id"][:8]
    ids = [p[0] for p in pairs]
    wire.require(
        len(set(ids)) == len(ids) == 8
        and ids[0] == pred["predicted"]["lemma_id"]
        and all(a[1] >= b[1] for a, b in zip(pairs, pairs[1:])),
        "Invalid eight marginal winners",
    )
    return ids


def choices(split, word_id, ids, dictionary):
    order = sorted(
        ids,
        key=lambda lid: (
            reservation.rank("tla-open-form-qwen-letter-v1", split, word_id, lid),
            lid,
        ),
    )
    return [
        {
            "letter": letter,
            "lemma_id": lid,
            "record": dictionary.get(lid),
            "dictionary_available": bool(dictionary.get(lid))
            and dictionary[lid]["status"] != "missing",
        }
        for letter, lid in zip(string.ascii_uppercase[:8], order, strict=True)
    ]


def payload(line, focal, position, options):
    content = (
        f"The focal word is word {position + 1} in reading order (one-based). "
        "Candidate letters, lemma IDs and dictionary records follow. A missing entry is unavailable.\n"
        + wire.compact(options).decode()
    )
    return wire.compact(
        {
            "model": wire.TAG,
            "stream": False,
            "keep_alive": "15m",
            "options": OPTIONS,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": content,
                    "images": [
                        base64.b64encode(im).decode("ascii") for im in (line, focal)
                    ],
                },
            ],
        }
    )


def answer(row, options):
    text = row["text"].strip()
    if row["stop"] != "eos" or re.fullmatch("[A-H]", text) is None:
        return None, None
    return text, next(v["lemma_id"] for v in options if v["letter"] == text)


def build_plan(native_sha):
    data.authenticate(data.FREEZE, native_sha)
    runtime.bound(SELECTED, SELECTED_SHA)
    runtime.bound(INDEPENDENT, SECOND_SHA)
    selected = runtime.load(SELECTED)["cases"]
    wire.require(selected == runtime.load(INDEPENDENT)["cases"], "Selections disagree")
    paths = (
        data.FREEZE,
        data.RECEIPT,
        data.FIT,
        SELECTED,
        INDEPENDENT,
        reservation.PROTOCOL,
        Path(__file__),
        Path(wire.__file__),
        Path(reservation.__file__),
        Path(prior.__file__),
        Path(runtime.__file__),
        data.previous.checked("fit.dictionary.json.gz"),
    )
    plan = {
        "bindings": {str(p.relative_to(data.ROOT)): wire.file_hash(p) for p in paths},
        "model": wire.TAG,
        "manifest_sha256": wire.MANIFEST_SHA,
        "system": SYSTEM,
        "options": OPTIONS,
        "cases": {},
    }
    images, calls = {}, {}
    dictionary = data.dictionary()
    with ZipFile(data.FREEZE.parent / "pixels.zip") as archive:
        for split in data.SPLITS:
            wanted = {r["line_id"]: r for r in selected[split]}
            out = {}
            for line in native.records(
                data.FREEZE.parent / (split + ".emissions.jsonl.gz")
            ):
                if line["id"] not in wanted:
                    continue
                source = wanted[line["id"]]
                word = line["words"][source["position"]]
                wire.require(
                    (line["source"], word["id"], word["focal_png"], word["oov"])
                    == (source["source"], source["id"], source["focal_png"], True),
                    "Bad focal address",
                )
                ids = ranked_ids(word["arms"]["backoff"])
                opt = choices(split, word["id"], ids, dictionary)
                for key in (source["source"], source["focal_png"]):
                    images[key] = archive.read(key + ".png")
                    wire.require(wire.digest(images[key]) == key, "Native PNG digest")
                out[word["id"]] = source | {"choices": opt, "native_top1": ids[0]}
            rows = []
            for i, wanted_row in enumerate(selected[split]):
                row = out[wanted_row["id"]]
                member = f"{split}/{i:02d}/choice.request.json"
                req = payload(
                    images[row["source"]],
                    images[row["focal_png"]],
                    row["position"],
                    row["choices"],
                )
                calls[member] = req
                rows.append(
                    row | {"request_member": member, "request_sha256": wire.digest(req)}
                )
            plan["cases"][split] = rows
    plan["requests_sha256"] = wire.digest(prior.archive(calls))
    return plan, images, calls


def durations(start, cpu):
    return {"seconds": monotonic() - start, "cpu_seconds": process_time() - cpu}


def measure(plan, images, calls, core, group, started):
    from ilm.tla_open_spelling import OpenReader

    pending = [
        (s, r, k)
        for s, r, k in prior.entries(plan)
        if not (WORK / k / "attempt.json").exists()
    ]
    if not pending:
        return
    t, cpu = monotonic(), process_time()
    reader = OpenReader.load(data.FIT.parent)
    cold = durations(t, cpu)
    t, cpu = monotonic(), process_time()
    dictionary = data.dictionary()
    cold_dict = durations(t, cpu)
    service = WORK / f"session-{os.getpid()}"
    startup = {
        "pid": os.getpid(),
        "reader_load": cold,
        "extra_dictionary_load": cold_dict,
    }
    wire.immutable(service.with_suffix(".start"), wire.compact(startup))
    t0 = monotonic()
    observations = []
    with wire.private_server(core, WORK / "runtime") as (url, version):
        ready = monotonic()
        for split, row, member in pending:
            # Reconstruct the native baseline from original pixels on the same case.
            line, focal = images[row["source"]], images[row["focal_png"]]
            t, cpu = monotonic(), process_time()
            result = reader.predict(line, mode="ordered")
            native_time = durations(t, cpu)
            t, cpu = monotonic(), process_time()
            ids = ranked_ids(result["words"][row["position"]])
            opt = choices(split, row["id"], ids, dictionary)
            req = payload(line, focal, row["position"], opt)
            projection = durations(t, cpu)
            wire.require(
                opt == row["choices"]
                and ids[0] == row["native_top1"]
                and req == calls[row["request_member"]],
                "Online reconstruction disagrees with sealed plan",
            )
            timing = {
                "pid": os.getpid(),
                "id": row["id"],
                "reader": native_time,
                "extra_projection": projection,
            }
            wire.immutable(WORK / member / "projection.json", wire.compact(timing))
            rec = wire.collect(WORK / member, url, req)
            try:
                model_list = requests.get(url + "/api/ps", timeout=5).json()["models"]
                vram = sum(
                    m["size_vram"]
                    for m in model_list
                    if m.get("digest") == wire.MANIFEST_SHA
                )
            except (KeyError, ValueError, requests.RequestException):
                vram = None
            observations.append(
                {
                    "id": row["id"],
                    "seconds_since_launch": monotonic() - t0,
                    "model_vram_bytes": vram,
                }
            )
            print(member, rec["status"], flush=True)
        try:
            ps = requests.get(url + "/api/ps", timeout=10).json()["models"]
        except (ValueError, KeyError, requests.RequestException):
            ps = None
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=uuid,name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        last = monotonic()
    observed_live = [
        o["seconds_since_launch"] for o in observations if o["model_vram_bytes"]
    ]
    final = startup | {
        "completed": True,
        "requests": len(pending),
        "version": version,
        "resident": ps,
        "residency_observations": observations,
        "first_to_last_positive_residency_seconds": max(observed_live)
        - min(observed_live)
        if observed_live
        else None,
        "gpu": gpu,
        "launch_to_ready_seconds": ready - t0,
        "server_seconds": monotonic() - t0,
        "ready_to_last_residency_seconds": last - ready,
        "elapsed_seconds": monotonic() - started,
        "affinity": sorted(os.sched_getaffinity(0)),
        "cgroup": {
            k: (group / k).read_text().strip()
            for k in (
                "memory.peak",
                "memory.max",
                "memory.swap.max",
                "memory.swap.peak",
                "cpu.stat",
                "cpu.max",
            )
        },
    }
    wire.immutable(service.with_suffix(".json"), wire.compact(final))


def sum_measures(rows):
    summary = {}
    for key in (
        "native",
        "native_cpu",
        "extra_projection",
        "extra_projection_cpu",
        "http",
        "combined",
        "ns_load",
        "ns_prompt_eval",
        "ns_eval",
        "ns_total",
        "prompt_tokens",
        "output_tokens",
    ):
        valid = [r[key] for r in rows if r[key] is not None]
        summary[key] = {"sum": sum(valid), "observed": len(valid)}
    return summary


def release(plan, images, calls, core, software):
    cases, raw, pictures, timings = {s: [] for s in data.SPLITS}, {}, {}, []
    for split, row, key in prior.entries(plan):
        body = calls[row["request_member"]]
        wire.require((WORK / key / "attempt.json").exists(), "Missing attempt ledger")
        rec = wire.collect(WORK / key, None, body)
        info, http, utf8, png = wire.output(rec, core)
        letter, lid = answer(info, row["choices"])
        info.update(
            row,
            letter=letter,
            predicted_lemma_id=lid,
            http_member=key + ".http",
            utf8_member=key + ".utf8",
        )
        cases[split].append(info)
        raw.update(
            {
                row["request_member"]: body,
                info["http_member"]: http,
                info["utf8_member"]: utf8,
            }
        )
        for image in (row["source"], row["focal_png"]):
            pictures[image + ".png"] = images[image]
        pictures[info["png"] + ".png"] = png
        cost = runtime.load(WORK / key / "projection.json")
        wire.require(cost["id"] == row["id"], "Projection timing address mismatch")
        n = cost["reader"]["seconds"]
        proj = cost["extra_projection"]["seconds"]
        h = info["seconds"]
        dr, tokens = info["durations"], info["token_counts"]
        timings.append(
            {
                "id": row["id"],
                "split": split,
                "pid": cost["pid"],
                "native": n,
                "native_cpu": cost["reader"]["cpu_seconds"],
                "extra_projection": proj,
                "extra_projection_cpu": cost["extra_projection"]["cpu_seconds"],
                "http": h,
                "combined": n + proj + h if h is not None else None,
                "ns_load": dr["load_duration"],
                "ns_prompt_eval": dr["prompt_eval_duration"],
                "ns_eval": dr["eval_duration"],
                "ns_total": dr["total_duration"],
                "prompt_tokens": tokens["prompt_eval_count"],
                "output_tokens": tokens["eval_count"],
            }
        )
    for s in data.SPLITS:
        wire.immutable(
            PUBLIC / (s + ".emissions.json"), wire.compact({"cases": cases[s]})
        )
    wire.immutable(PUBLIC / "raw.zip", prior.archive(raw))
    wire.immutable(PUBLIC / "pixels.zip", prior.archive(pictures))
    sessions = []
    starts = sorted(WORK.glob("session-*.start"))
    for start in starts:
        done = start.with_suffix(".json")
        sessions.append(
            runtime.load(done)
            if done.exists()
            else runtime.load(start) | {"completed": False}
        )
    costs = {
        "cases": timings,
        "all": sum_measures(timings),
        "after_first": sum_measures(timings[1:]),
        "services": sessions,
    }
    wire.immutable(PUBLIC / "cost.json", wire.compact(costs))
    freeze = {
        "bindings": plan["bindings"],
        "files": {f: wire.file_hash(PUBLIC / f) for f in FILES},
        "software": software,
        "requests": len(timings),
        "stops": Counter(a["stop"] for rs in cases.values() for a in rs),
        "parseable": sum(a["letter"] is not None for rs in cases.values() for a in rs),
    }
    wire.immutable(PUBLIC / "freeze.json", wire.compact(freeze))


def verify(plan, calls, images, core):
    freeze = runtime.load(PUBLIC / "freeze.json")
    wire.require(
        freeze["bindings"] == plan["bindings"] and set(freeze["files"]) == set(FILES),
        "Incomplete Qwen freeze",
    )
    runtime.validate_files(PUBLIC, freeze["files"])
    costs = runtime.load(PUBLIC / "cost.json")
    all_rows = []
    with ZipFile(PUBLIC / "raw.zip") as raw, ZipFile(PUBLIC / "pixels.zip") as pics:
        wire.require(
            len(raw.namelist()) == 3 * len(calls) == len(set(raw.namelist())),
            "Wire archive cardinality",
        )
        for s in data.SPLITS:
            outputs = runtime.load(PUBLIC / (s + ".emissions.json"))["cases"]
            for row, out in zip(plan["cases"][s], outputs, strict=True):
                wire.require(
                    all(out[k] == v for k, v in row.items()),
                    "Different reserved ordinal or choices",
                )
                body = raw.read(row["request_member"])
                wire.require(
                    wire.digest(body) == row["request_sha256"]
                    and body == calls[row["request_member"]],
                    "Wire request differs",
                )
                http = raw.read(out["http_member"])
                record = {k: out[k] for k in ("status", "http", "seconds", "error")}
                record["body64"] = base64.b64encode(http).decode()
                expected, _, text, png = wire.output(record, core)
                wire.require(
                    all(out[k] == v for k, v in expected.items())
                    and raw.read(out["utf8_member"]) == text
                    and pics.read(out["png"] + ".png") == png,
                    "HTTP readback differs",
                )
                for k in ("source", "focal_png"):
                    wire.require(
                        pics.read(row[k] + ".png") == images[row[k]],
                        "Supplied PNG differs",
                    )
                wire.require(
                    answer(expected, row["choices"])
                    == (out["letter"], out["predicted_lemma_id"]),
                    "Letter or lemma differs",
                )
                all_rows.append(out)
    wire.require(
        [r["id"] for r in costs["cases"]] == [r["id"] for r in all_rows]
        and costs["all"] == sum_measures(costs["cases"])
        and costs["after_first"] == sum_measures(costs["cases"][1:]),
        "Cost table differs",
    )
    wire.require(
        len(all_rows) == freeze["requests"]
        and freeze["parseable"] == sum(r["letter"] is not None for r in all_rows)
        and Counter(r["stop"] for r in all_rows) == freeze["stops"],
        "Denominator mismatch",
    )
    return wire.file_hash(PUBLIC / "freeze.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "verify"))
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    started = monotonic()
    plan, images, calls = build_plan(args.native_sha256)
    if args.mode == "plan":
        wire.immutable(PUBLIC / "requests.zip", prior.archive(calls))
        wire.immutable(PUBLIC / "plan.json", wire.compact(plan))
        print(wire.file_hash(PUBLIC / "plan.json"))
        return
    runtime.bound(PUBLIC / "plan.json", args.plan_sha256)
    wire.require(
        (PUBLIC / "plan.json").read_bytes() == wire.compact(plan), "Different plan"
    )
    runtime.bound(PUBLIC / "requests.zip", plan["requests_sha256"])
    core = wire.runtime()
    if args.mode == "run" and not (PUBLIC / "freeze.json").exists():
        group = runtime.cgroup()
        WORK.mkdir(exist_ok=True, parents=True)
        with (WORK / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            software = wire.software(core)
            measure(plan, images, calls, core, group, started)
            release(plan, images, calls, core, software)
    print(verify(plan, calls, images, core))


if __name__ == "__main__":
    main()
