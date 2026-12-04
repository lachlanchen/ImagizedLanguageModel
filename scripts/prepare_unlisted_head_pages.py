"""Freeze head-only analyses first, then build both evidence pages from addressed base senses."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm import derivative_ink as ink
from ilm.derivative_base_sense import read_base_sense
from ilm.pictured_head_analysis import JointReader
from scripts.define_from_head import publish
from scripts.etym import affix_definition_data as data
from scripts.etym import unlisted_head_data as unlisted

PROTOCOL = data.ROOT / "references/unlisted_head_writing_protocol.md"
PUBLIC = data.PUBLIC.with_name("unlisted_head_pages")
OPTICAL = data.PUBLIC.with_name("unlisted_head_analysis")
FIT = data.ROOT / "models/pictured_head_analysis/fit.json"
FIT_SHA = "b1f06fca61145d8e3994048078e514c2c4033066aa6aa0e2a872ed1dbecb6eb5"
ASSESS = data.PUBLIC.with_name("derivative_head_assessment") / "result.json"
ASSESS_SHA = "3b0f6a1d29f4919fc6b4aec48677abc18800a67b24601fffd1a6bfdcfa5847e5"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def finish(stage, folder, name, rows, bindings, **fields):
    data.check(len(rows) == len({r["id"] for r in rows}) == 48, "Wrong number of headwords")
    (stage / name).write_bytes(gzip.compress(b"".join(map(dump, rows)), mtime=0))
    files = {p.name: data.sha(p) for p in stage.iterdir()}
    rel = {str(Path(p).resolve().relative_to(data.ROOT)): pin for p, pin in bindings.items()}
    data.check(all(data.sha(data.ROOT / path) == pin for path, pin in rel.items()), "Changed binding")
    (stage / "freeze.json").write_bytes(dump(dict(bindings=rel, files=files, **fields)))
    stage.rename(folder)
    return data.sha(folder / "freeze.json")


def predict():
    data.read(FIT, FIT_SHA)
    data.read(ASSESS, ASSESS_SHA)
    before = perf_counter()
    reader = JointReader.load(FIT.parent)
    restore_seconds = perf_counter() - before
    rows = []
    for split in data.SPLITS:
        for record in unlisted.inputs(split):
            before = perf_counter()
            result = reader.predict(record["png"], arm="joint")
            seconds = perf_counter() - before
            rows.append(dict(id=record["id"], split=split, group=record["group"], ordinal=record["ordinal"],
                             head_png=record["source"], analysis=result, analyze_seconds=seconds))
    bindings = {unlisted.RESERVATION: unlisted.RESERVATION_SHA256, FIT: FIT_SHA, ASSESS: ASSESS_SHA,
                PROTOCOL: data.sha(PROTOCOL), Path(__file__): data.sha(Path(__file__))}
    fitted = data.read(FIT, FIT_SHA)
    for path, pin in fitted["bindings"].items():
        bindings[data.ROOT / path] = pin
    for name, pin in fitted["files"].items():
        bindings[FIT.parent / name] = pin
    with TemporaryDirectory(dir=OPTICAL.parent) as path:
        return finish(Path(path), OPTICAL, "analyses.jsonl.gz", rows, bindings,
                      restore_seconds=restore_seconds, counted=len(rows))


def pages(optical_sha, native_sha=None, qwen_sha=None):
    optical = data.read(OPTICAL / "freeze.json", optical_sha)
    rows = list(data.records(OPTICAL / "analyses.jsonl.gz", optical["files"]["analyses.jsonl.gz"]))
    earlier_heads = {r["head"] for split in data.SPLITS for r in data.inputs(split)}
    sources = [r for split in data.SPLITS for r in unlisted.inputs(split)]
    supplied = [r for split in data.SPLITS for r in unlisted.attestations(split)]
    base_queries = {r["analysis"]["base"] for r in rows if r["analysis"]["status"] == "ok"}
    base_queries.update(r["base"] for r in supplied)
    if base_queries & earlier_heads:
        data.check(native_sha and qwen_sha, "A proposed base is an earlier protected derivative; wait for both releases")
        data.authenticate(native_sha, qwen_sha)
    roster = data.read(unlisted.RESERVATION, unlisted.RESERVATION_SHA256)
    bindings = {
        OPTICAL / "freeze.json": optical_sha, unlisted.RESERVATION: unlisted.RESERVATION_SHA256,
        unlisted.PUBLIC / "formation.jsonl": roster["private_formation_sha256"],
        unlisted.PUBLIC / "sources.zip": roster["pixels_sha256"],
        PROTOCOL: data.sha(PROTOCOL), FIT: FIT_SHA,
    }
    for module in ("scripts/define_from_head.py", "ilm/derivative_base_sense.py", "scripts/etym/unlisted_head_data.py"):
        path = data.ROOT / module
        bindings[path] = data.sha(path)
    if native_sha and qwen_sha:
        bindings.update({data.NATIVE / "freeze.json": native_sha, data.QWEN / "freeze.json": qwen_sha})
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        stage = Path(tmp)
        seen = set()
        with ZipFile(stage / "pixels.zip", "w") as bank:
            def store(raw):
                h = data.digest(raw)
                if h not in seen:
                    bank.writestr(h + ".png", raw)
                    seen.add(h)
                return h

            # Complete all live-model page constructions before consulting any attested base sense.
            for r, source in zip(rows, sources, strict=True):
                data.check(all(r[k] == source[k] for k in ("id", "group", "split", "ordinal"))
                           and r["head_png"] == store(source["png"]), "Source substitution")
                before = perf_counter()
                outputs, trace = publish(source["png"], r["analysis"])
                seconds = perf_counter() - before
                recovered = outputs.get("page.png")
                r.update(page_png=store(recovered) if recovered else None, page_status=trace["page_status"],
                         base_sense=trace["base_sense"], page_build_seconds=seconds)

            for r, original in zip(rows, supplied, strict=True):
                data.check(original["id"] == r["id"] and original["head"] == r["analysis"]["head"],
                           "Wrong supplied analysis")
                gloss, addr = read_base_sense(original["base"])
                data.check([addr["pos"], addr["offset"]] == original["wordnet_base_first"], "Wrong first base sense")
                page = ink.source(original["head"], original["base"], original["affix"], gloss)
                r["attested_page_png"] = store(page)
        with ZipFile(stage / "pixels.zip") as bank:
            for h in seen:
                data.check(data.digest(bank.read(h + ".png")) == h, "Wrong page bytes")
        counts = {s: dict(enrolled=sum(r["split"] == s for r in rows),
                          recovered=sum(r["split"] == s and r["page_png"] is not None for r in rows),
                          exact_input=sum(r["split"] == s and r["page_png"] == r["attested_page_png"] for r in rows))
                  for s in data.SPLITS}
        return finish(stage, PUBLIC, "pages.jsonl.gz", rows, bindings, counts=counts,
                      restore_seconds=optical["restore_seconds"],
                      protected_head_intersection=len(base_queries & earlier_heads))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("predict")
    p = sub.add_parser("pages")
    p.add_argument("--optical-sha", required=True)
    p.add_argument("--native-sha")
    p.add_argument("--qwen-sha")
    a = parser.parse_args()
    if (OPTICAL if a.mode == "predict" else PUBLIC).exists():
        raise SystemExit("Original release exists")
    print(predict() if a.mode == "predict" else pages(a.optical_sha, a.native_sha, a.qwen_sha))
