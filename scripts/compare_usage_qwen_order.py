"""Check order dependence of the frozen local comparator on image and text inputs."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import requests
from scripts import compare_usage_qwen as q
from scripts.etym import prepare_kaikki_chinese_senses as data

OUT = q.ROOT / "references/evidence/usage_qwen_order"
EXPECTED = "c7a306e92f45a8c040c83d244f90259bf530559bb7cfb9000504619d9dbcaef2"
TEXT = "Read the Chinese headword and its use below. Which English definition fits the headword as used here? Return the requested JSON choice."


def gather():
    if (
        q.hashfile(q.OUT / "outputs.json") != EXPECTED
        or q.hashfile(q.MANIFEST) != q.MANIFEST_SHA
    ):
        raise ValueError("Changed original comparator or model")
    rows = [
        r["request"]
        for r in json.loads((q.OUT / "outputs.json").read_bytes())["rows"]
        if r["request"]["arm"] == "choice"
    ]
    heads = {r["id"]: r for r in data.dev_sources()}
    bank = data.palette()
    planned = []
    for mode, reverse in (("image", True), ("text", False), ("text", True)):
        for row in rows:
            h = heads[row["id"]]
            example = next(v for v in h["examples"] if v["id"] == row["example"])
            opts = list(h["candidates"])
            keys = [h["head"], example["keys"], *[v["keys"] for v in opts]]
            raw = list(row["images"])
            for seq, digest in zip(keys, raw, strict=True):
                buf = BytesIO()
                data.strip(seq, bank).save(buf, format="PNG")
                if sha256(buf.getvalue()).hexdigest() != digest:
                    raise ValueError("Text rendering differs from observed image")
            if reverse:
                opts.reverse()
                raw[2:] = reversed(raw[2:])
            prompt = (
                q.PROMPTS["choice"]
                if mode == "image"
                else (
                    f"{TEXT}\nHeadword: {h['head_text']}\nUsage: {example['text']}\nA: {opts[0]['text']}\nB: {opts[1]['text']}"
                )
            )
            planned.append(
                dict(
                    id=h["id"],
                    example=row["example"],
                    mode=mode,
                    reverse=reverse,
                    prompt=prompt,
                    ink=raw,
                )
            )
    OUT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        prior_outputs_sha256=EXPECTED,
        source_sha256=q.FREEZE,
        model=q.MANIFEST_SHA,
        requests=planned,
        code=q.hashfile(Path(__file__)),
        protocol=q.hashfile(q.ROOT / "references/usage_qwen_order_protocol.md"),
    )
    if (OUT / "plan.json").exists() and json.loads(
        (OUT / "plan.json").read_bytes()
    ) != spec:
        raise ValueError("Changed diagnostic")
    q.save(OUT / "plan.json", spec)
    if (OUT / "outputs.json").exists():
        raise SystemExit("Terminal comparison exists")
    start = monotonic()
    log = q.WORK / "order.jsonl"
    records = (
        [json.loads(s) for s in log.read_bytes().splitlines()] if log.exists() else []
    )
    pin = q.hashfile(OUT / "plan.json")
    if any(r["plan"] != pin or r["i"] != i for i, r in enumerate(records)):
        raise ValueError("Partial state mismatch")
    with q.gpu_claim(), q.local_server() as (url, version), ZipFile(
        q.SOURCE / "pixels.zip"
    ) as z, log.open("a") as stream:
        for i in range(len(records), len(planned)):
            req = planned[i]
            msg = dict(role="user", content=req["prompt"])
            if req["mode"] == "image":
                msg["images"] = []
                for h in req["ink"]:
                    raw = z.read(h + ".png")
                    if sha256(raw).hexdigest() != h:
                        raise ValueError("Changed PNG")
                    msg["images"].append(base64.b64encode(raw).decode())
            res = requests.post(
                url + "/api/chat",
                json=dict(
                    model=q.TAG,
                    stream=False,
                    keep_alive="10m",
                    format=q.SCHEMA,
                    messages=[msg],
                    options=dict(
                        temperature=0,
                        seed=20261204,
                        num_predict=24,
                        num_ctx=32768,
                        num_thread=2,
                    ),
                ),
                timeout=120,
            )
            res.raise_for_status()
            obj = res.json()
            record = dict(
                i=i,
                plan=pin,
                raw=obj["message"]["content"],
                stop=obj.get("done_reason"),
                duration_ns=obj.get("total_duration"),
            )
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if len(records) % 24 == 0:
                print(len(records), "of", len(planned), flush=True)
    q.save(
        OUT / "outputs.json",
        dict(rows=records, seconds=monotonic() - start, version=version, plan=pin),
    )
    print(q.hashfile(OUT / "outputs.json"))


def score(expected):
    if (
        q.hashfile(OUT / "outputs.json") != expected
        or q.hashfile(q.OUT / "outputs.json") != EXPECTED
    ):
        raise ValueError("Unrecognized output")
    spec = json.loads((OUT / "plan.json").read_bytes())
    fresh = json.loads((OUT / "outputs.json").read_bytes())
    if fresh["plan"] != q.hashfile(OUT / "plan.json"):
        raise ValueError("Changed queries")
    joined = {}

    def add(req, row, mode, rev):
        try:
            pos = (
                ["A", "B"].index(json.loads(row["raw"])["choice"])
                if row["stop"] == "stop"
                else None
            )
        except (ValueError, TypeError, KeyError):
            pos = None
        joined.setdefault((req["id"], req["example"]), {})[(mode, rev)] = pos

    for row in json.loads((q.OUT / "outputs.json").read_bytes())["rows"]:
        req = row["request"]
        if req["arm"] == "choice":
            add(req, row, "image", False)
    for req, row in zip(spec["requests"], fresh["rows"], strict=True):
        add(req, row, req["mode"], req["reverse"])
    refs = {r["id"]: r["targets"] for r in data.dev_refs()}
    sources = {r["id"]: r for r in data.dev_sources()}
    out = {}
    for mode in ("image", "text"):
        per_head = {}
        position = Counter()
        for (ident, example), choice in joined.items():
            p, r = choice[mode, False], choice[mode, True]
            index = [v["id"] for v in sources[ident]["examples"]].index(example)
            gold = refs[ident][index]
            flags = [p == gold, r == 1 - gold]
            position.update(
                k
                for k, flag in (
                    ("A_original", p == 0),
                    ("A_reversed", r == 0),
                    ("same_meaning", p is not None and r == 1 - p),
                    ("both_orders_correct", all(flags)),
                )
                if flag
            )
            per_head.setdefault(ident, []).append(flags)
        if len(per_head) != 24 or any(len(v) != 2 for v in per_head.values()):
            raise ValueError("Lost panel")
        out[mode] = dict(
            position,
            individual=[
                sum(int(v[j]) for head in per_head.values() for v in head)
                for j in (0, 1)
            ],
            both_heads=[
                sum(all(v[j] for v in head) for head in per_head.values())
                for j in (0, 1)
            ],
            both_examples_both_orders=sum(
                all(all(v) for v in head) for head in per_head.values()
            ),
        )
    q.save(OUT / "score.json", dict(outputs_sha256=expected, summary=out))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-output-sha256")
    args = parser.parse_args()
    if args.score_output_sha256:
        score(args.score_output_sha256)
    else:
        gather()
