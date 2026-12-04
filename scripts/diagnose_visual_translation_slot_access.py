"""Measure the decoder's access to true/donor English vectors on fixed FIT sources."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.translation_writer import Condition, Translator
from scripts.etym import visual_translation_partition as split
from scripts.write_visual_usage import open_png

ROOT = split.corpus.ROOT
MODEL = ROOT / "models/visual_translation_writer"
OUT = ROOT / "references/evidence/visual_translation_slot_access"
PROTO = ROOT / "references/visual_translation_slot_access_protocol.md"
FIT = MODEL / "fit_index.jsonl.gz"
ROSTER = OUT / "roster.json"
DOMAINS = ("tatoeba", "kaikki")
ARMS = ("source_predicted", "source_own", "source_wrong", "own_only", "wrong_only")
CONTRASTS = (
    ("source_own", "source_predicted"),
    ("source_wrong", "source_predicted"),
    ("source_own", "source_wrong"),
    ("own_only", "wrong_only"),
    ("source_own", "own_only"),
    ("source_wrong", "wrong_only"),
)
H = split.H


def digest(raw):
    return sha256(raw).hexdigest()


def physical(keys):
    return digest(b"".join(map(bytes.fromhex, keys)))


def read(path):
    return json.loads(path.read_bytes())


def dumps(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()


def check(path, expected):
    if H(path) != expected:
        raise ValueError(f"Changed binding {path}")


def bindings():
    paths = {
        MODEL
        / "comparison.json": "b2acd2eb53e8569e73cab927e440881ccc6c9c84afbc20ea42cee51dfb283e95",
        FIT: "bcbd263335c71dd13e036af71bca25c1e59e8fce976858485753b113d58a2136",
    }
    for p, h in paths.items():
        check(p, h)
    comp = read(MODEL / "comparison.json")
    terminal = MODEL / "genuine"
    paths[terminal / "fit.json"] = comp["fit_sha256"]["genuine"]
    check(terminal / "fit.json", paths[terminal / "fit.json"])
    receipt = read(terminal / "fit.json")
    for n, h in receipt["files"].items():
        paths[terminal / n] = h
    for name in (
        "scripts/etym/visual_translation_partition.py",
        "ilm/visual_lm/translation_writer.py",
        "ilm/visual_lm/usage_writer.py",
        str(split.RECEIPT.relative_to(ROOT)),
    ):
        paths[ROOT / name] = receipt["pins"][name]
    for p, h in paths.items():
        check(p, h)
    return {str(p.relative_to(ROOT)): h for p, h in paths.items()}


def select():
    best = {d: {} for d in DOMAINS}
    for i, row in enumerate(split.native.read_rows(FIT)):
        domain, component, ident = (row[k] for k in ("domain", "component", "id"))
        rank = digest(
            "|".join(("translation-slot-access-v1", domain, component, ident)).encode(
                "utf8"
            )
        )
        candidate = (rank, i, component)
        if component not in best[domain] or candidate < best[domain][component]:
            best[domain][component] = candidate
    chosen = {}
    used = set()
    for domain in DOMAINS:
        taken = 0
        for rank, i, component in sorted(best[domain].values()):
            if component not in used:
                used.add(component)
                chosen[i] = rank
                taken += 1
                if taken == 32:
                    break
        if taken != 32:
            raise ValueError("Insufficient distinct FIT components")
    rows = []
    for i, row in enumerate(split.native.read_rows(FIT)):
        if i in chosen:
            rows.append(
                dict(
                    fit_index=i,
                    rank_sha256=chosen[i],
                    id=row["id"],
                    domain=row["domain"],
                    component=row["component"],
                    teacher_index=row["teacher_index"],
                    source_ink_sha256=physical(row["zh"]),
                    target_ink_sha256=physical(row["en"]),
                )
            )
    for d in DOMAINS:
        group = [r for r in rows if r["domain"] == d]
        for offset in range(1, len(group)):
            donors = group[offset:] + group[:offset]
            if all(
                r["teacher_index"] != t["teacher_index"]
                and r["target_ink_sha256"] != t["target_ink_sha256"]
                for r, t in zip(group, donors, strict=True)
            ):
                break
        else:
            raise ValueError("No all-distinct same-domain cyclic shift")
        for r, t in zip(group, donors, strict=True):
            r.update(
                donor_id=t["id"],
                donor_fit_index=t["fit_index"],
                domain_cyclic_offset=offset,
            )
    return rows


def reserve():
    content = dumps(dict(protocol_sha256=H(PROTO), bindings=bindings(), rows=select()))
    OUT.mkdir(parents=True, exist_ok=True)
    if ROSTER.exists():
        if ROSTER.read_bytes() != content:
            raise ValueError("Conflicting existing roster")
    else:
        tmp = ROSTER.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(ROSTER)
    print("64 FIT rows", H(ROSTER))


def named_zip(path, items):
    with ZipFile(path, "w") as z:
        for n, raw in sorted(items.items()):
            info = ZipInfo(n)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, raw)


def ink_keys(raw):
    im = open_png(raw)
    if im.mode == "L" and im.size == (1, 32) and im.getextrema() == (255, 255):
        return ()
    return motor.read_image(im)[0]


def with_slot(net, source, vector, keep_source):
    slot = net.slot(torch.from_numpy(vector).reshape(1, -1)).reshape(1, 1, -1)
    if keep_source:
        memory = torch.cat((source.memory[:, :-1], slot), dim=1)
        mask = source.mask
    else:
        memory = slot
        mask = torch.zeros((1, 1), dtype=torch.bool)
    return Condition(memory, mask, vector)


def summarize(rows):
    result = {}
    for d in ("all", *DOMAINS):
        sample = [r for r in rows if d == "all" or r["domain"] == d]
        arms = {}
        for a in ARMS:
            records = [r["arms"][a] for r in sample]
            total = sum(v["nll"] for v in records)
            events = sum(r["events"] for r in sample)
            stops = Counter(v["stop"] for v in records)
            arms[a] = dict(
                exact=sum(v["exact"] for v in records),
                eos=stops["eos"],
                cap=stops["cap"],
                mean_length=fmean(v["length"] for v in records),
                nll=total,
                events=events,
                pooled_nats_per_event=total / events,
                mean_row_nats_per_event=fmean(v["nats_per_event"] for v in records),
            )
        pairs = {}
        for a, b in CONTRASTS:
            aa = [r["arms"][a] for r in sample]
            bb = [r["arms"][b] for r in sample]
            diff = [x["nats_per_event"] - y["nats_per_event"] for x, y in zip(aa, bb)]
            tally = Counter((x["exact"], y["exact"]) for x, y in zip(aa, bb))
            pairs[a + "_vs_" + b] = dict(
                changed=sum(
                    (x["png"], x["stop"]) != (y["png"], y["stop"])
                    for x, y in zip(aa, bb)
                ),
                gains=tally[True, False],
                losses=tally[False, True],
                both=tally[True, True],
                neither=tally[False, False],
                mean_row_nats_difference=fmean(diff),
                pooled_nats_difference=arms[a]["pooled_nats_per_event"]
                - arms[b]["pooled_nats_per_event"],
                lower_loss_rows=sum(v < 0 for v in diff),
                equal_loss_rows=sum(v == 0 for v in diff),
            )
        result[d] = dict(n=len(sample), arms=arms, paired=pairs)
    return result


def selection(rows):
    return {
        a + "_" + name: next(
            (r["id"] for r in rows if r["arms"][a]["exact"] == hit), None
        )
        for a in ARMS
        for name, hit in (("first_match", True), ("first_miss", False))
    }


def audit(rows, images, roster):
    if len(rows) != 64 or len({r["component"] for r in rows}) != 64:
        raise ValueError("Incomplete cohort")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate FIT address")
    for r, expected in zip(rows, roster, strict=True):
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError("Roster or donor differs")
        src = ink_keys(images[r["source"]])
        target = ink_keys(images[r["target"]])
        if (
            physical(src) != r["source_ink_sha256"]
            or physical(target) != r["target_ink_sha256"]
            or len(target) + 1 != r["events"]
        ):
            raise ValueError("Source, target or EOS count differs")
        donor = by_id[r["donor_id"]]
        if (
            donor["domain"] != r["domain"]
            or donor["target"] == r["target"]
            or donor["true_vector_sha256"] != r["wrong_vector_sha256"]
        ):
            raise ValueError("Invalid same-domain contrast")
        other = donor["arms"]["own_only"]
        if any(
            r["arms"]["wrong_only"][k] != other[k] for k in ("png", "stop", "length")
        ):
            raise ValueError("An isolated vector has a source-dependent answer")
        for a in ARMS:
            rec = r["arms"][a]
            keys = ink_keys(images[rec["png"]])
            if (
                len(keys) != rec["length"]
                or rec["stop"] not in ("eos", "cap")
                or len(keys) > 192
                or (rec["stop"] == "cap" and len(keys) != 192)
            ):
                raise ValueError("Answer or stop differs")
            if rec["exact"] != (rec["stop"] == "eos" and keys == target):
                raise ValueError("Credit differs from original ink")
            if (
                rec["nll"] <= 0
                or not np.isfinite(rec["nll"])
                or rec["nats_per_event"] != rec["nll"] / r["events"]
            ):
                raise ValueError("Invalid reference likelihood")


@torch.inference_mode()
def run(expected_sha):
    if (OUT / "result.json").exists():
        raise FileExistsError("A completed result already exists; use verify")
    check(ROSTER, expected_sha)
    roster = read(ROSTER)
    if roster["bindings"] != bindings() or H(PROTO) != roster["protocol_sha256"]:
        raise ValueError("Inputs changed after reservation")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = monotonic()
    selected = {r["fit_index"]: r for r in roster["rows"]}
    fit = {}
    for i, r in enumerate(split.train()):
        if i in selected:
            address = selected[i]
            if (
                r.id,
                r.domain,
                r.component,
                r.teacher_index,
                physical(r.zh),
                physical(r.en),
            ) != (
                address["id"],
                address["domain"],
                address["component"],
                address["teacher_index"],
                address["source_ink_sha256"],
                address["target_ink_sha256"],
            ):
                raise ValueError("FIT projection mismatch")
            fit[r.id] = r
    if len(fit) != 64:
        raise ValueError("Missing admitted row")
    reader = split.fit_targets()
    vectors = {i: reader[i] for i in fit}
    palette = split.palette()
    runtime = Translator.load(MODEL / "genuine")
    images = {}
    rows = []
    for n, address in enumerate(roster["rows"], 1):
        sid = address["id"]
        donor = address["donor_id"]
        row = fit[sid]
        im = split.png(row.zh, palette)
        golden = split.png(row.en, palette)
        images[digest(im)] = im
        images[digest(golden)] = golden
        state = runtime.condition(im)
        own = vectors[sid]
        wrong = vectors[donor]
        if any(
            v.dtype != np.float32
            or v.shape != (1024,)
            or abs(np.linalg.norm(v) - 1) > 1e-5
            for v in (own, wrong, state.vector)
        ):
            raise ValueError("Invalid native or cached vector")
        target = motor.pad([(*runtime.inventory.ids_of(row.en), motor.END)], "cpu")
        memory = (
            state,
            with_slot(runtime.model, state, own, True),
            with_slot(runtime.model, state, wrong, True),
            with_slot(runtime.model, state, own, False),
            with_slot(runtime.model, state, wrong, False),
        )
        rec = dict(
            **address,
            source=digest(im),
            target=digest(golden),
            events=len(row.en) + 1,
            predicted_vector_sha256=digest(state.vector.tobytes()),
            true_vector_sha256=digest(own.tobytes()),
            wrong_vector_sha256=digest(wrong.tobytes()),
            arms={},
        )
        for a, s in zip(ARMS, memory, strict=True):
            loss, count = runtime.model.costs_with_memory(s.memory, s.mask, target)
            nll = float(loss.item())
            if int(count.item()) != rec["events"]:
                raise ValueError("Incomplete reference scoring")
            raw, stop, length = runtime.free(s)
            k = digest(raw)
            images[k] = raw
            rec["arms"][a] = dict(
                png=k,
                stop=stop,
                length=length,
                exact=(stop == "eos" and ink_keys(raw) == row.en),
                nll=nll,
                nats_per_event=nll / rec["events"],
            )
        rows.append(rec)
        if n % 16 == 0:
            print("FIT rows", n, flush=True)
    audit(rows, images, roster["rows"])
    first = selection(rows)
    by_id = {r["id"]: r for r in rows}
    spec = {}
    for label, sid in first.items():
        if sid is None:
            continue
        r = by_id[sid]
        d = by_id[r["donor_id"]]
        named = dict(
            source=r["source"],
            target=r["target"],
            donor_source=d["source"],
            donor_target=d["target"],
            **{a: v["png"] for a, v in r["arms"].items()},
        )
        for name, h in named.items():
            spec[f"{label}/{name}.png"] = images[h]
        spec[f"{label}/case.json"] = dumps(r)
    with TemporaryDirectory(dir=OUT) as td:
        stage = Path(td)
        (stage / "rows.json").write_bytes(dumps(rows))
        named_zip(stage / "pixels.zip", {h + ".png": b for h, b in images.items()})
        named_zip(stage / "specimens.zip", spec)
        result = dict(
            protocol_sha256=H(PROTO),
            roster_sha256=expected_sha,
            code_sha256=H(Path(__file__)),
            seconds=monotonic() - start,
            threads=torch.get_num_threads(),
            torch_version=torch.__version__,
            counts=summarize(rows),
            examples=first,
            files={p.name: H(p) for p in stage.iterdir()},
        )
        (stage / "result.json").write_bytes(dumps(result))
        for n in ("rows.json", "pixels.zip", "specimens.zip", "result.json"):
            (stage / n).replace(OUT / n)
    print(H(OUT / "result.json"))


def verify():
    r = read(OUT / "result.json")
    check(ROSTER, r["roster_sha256"])
    for n, h in r["files"].items():
        check(OUT / n, h)
    rows = read(OUT / "rows.json")
    with ZipFile(OUT / "pixels.zip") as z:
        images = {Path(n).stem: z.read(n) for n in z.namelist()}
    if any(digest(v) != k for k, v in images.items()):
        raise ValueError("Incorrect native image address")
    audit(rows, images, read(ROSTER)["rows"])
    if (summarize(rows), selection(rows)) != (r["counts"], r["examples"]):
        raise ValueError("Native recount differs")
    print("Verified FIT-only result", H(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("reserve", "run", "verify"))
    p.add_argument("--roster-sha256")
    args = p.parse_args()
    if args.operation == "reserve":
        reserve()
    elif args.operation == "run":
        run(args.roster_sha256)
    else:
        verify()
