"""Independently authenticate phrase and relay outputs, then join edition references."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

from scripts import assess_visual_usage as audit
from scripts import assess_tla_phrase_readings as reading
from scripts.compare_qwen_fresh_translation import raw_fields
from scripts.compare_qwen_pictured_translation import render
from scripts.etym import (
    tla_phrase_translation_data as data,
    tla_translation_data as original,
)
from scripts.reserve_tla_phrase_assessment import (
    ARMS,
    NATIVE,
    PUB,
    RELAY,
    ROOT,
    SPLITS,
    checked,
    decode,
    require,
)
from scripts.review_tla_translation import canon
from scripts.score_tla_glossary_assessment import SYSTEM, USER_PREFIX
from scripts.score_tla_translation import gzip_jsonl, pin, png_bank, target_readings

RESERVATION_SHA = "8f616e411fbb09edf5c31847367fde725c77fab685e5f427c559493378f37a63"
DATA_SHA = "10c1f8ad74ec8c10029d66bec8c6c35358dde12caf49b104393d732a9eac1a4d"
CUE_CENSUS = "44bd006b3e9ea87a321b4c98d0ba53916a37058d311f1faa8ceaa7b0c1f90362"


def fit_inventory():
    by_id = {r.id: r for r in data.train()}
    require(len(by_id) == 12712, "Incorrect FIT inventory")
    return by_id, {r.target for r in by_id.values()}


def verify_phrases(source, seq, path, fit, target_words):
    """Reconstruct the whole reply, source coverage and witnessed ink transfers."""
    source_words = tuple(w for w in source if w)
    cursor = 0
    output = []
    emitted = 0
    transferred = 0
    for edge in path:
        start, end = edge["start"], edge["end"]
        w = edge["witness"]
        train = fit[w["id"]]
        a, b = w["source"]
        c, d = w["target"]
        train_source = tuple(word for word in train.source if word)
        require(
            train.component == w["component"]
            and start == cursor
            and start < end <= len(source_words)
            and 1 <= end - start <= 3
            and 0 <= a < b <= len(train_source)
            and b - a == end - start
            and 0 <= c <= d <= len(train.target)
            and d - c <= 6,
            "Invalid phrase witness",
        )
        slots = train.target[c:d]
        ids = edge["target_ids"]
        require(
            all(isinstance(i, int) and 0 <= i < len(target_words) for i in ids)
            and tuple(target_words[i] for i in ids) == slots
            and (edge["out_start"], edge["out_end"])
            == (len(output), len(output) + len(slots)),
            "Target IDs or output interval differ from the witnessed slots",
        )
        output.extend(slots)
        if slots:
            emitted += 1
            transferred += int(source_words[start:end] != train_source[a:b])
        else:
            require(end - start == 1, "Deletion must have a one-word source")
        cursor = end
    require(
        cursor == len(source_words) and tuple(output) == seq,
        "Witnesses fail to reconstruct answer",
    )
    return emitted, transferred


def inspect_native(out, source, pixels, fit, inventory, target_words):
    blob = pixels[out["png"]]
    seq = decode(blob)
    require(
        out["length"] == sum(map(len, seq)) + max(0, len(seq) - 1)
        and (original.render_known(out["text"]) if out["text"] else ()) == seq
        and out["verbatim_train"] == (seq in inventory)
        and out["stop"] == ("eos" if seq else "empty"),
        "Incorrect native pixels, reading, membership, length or stop",
    )
    status = out["status"]
    trace = out["trace"]
    transfer = 0
    if status in ("nearest", "fallback_nearest"):
        require(
            fit[trace["training_id"]].target == seq
            and trace["segments"] == []
            and out["composition"] is None,
            "Intact nearest FIT address mismatch",
        )
        kind = "fallback" if status == "fallback_nearest" else "nearest"
    elif status == "empty_source":
        require(not any(source) and not seq, "Empty-source status for nonempty line")
        kind = "empty"
    else:
        segments = trace["segments"]
        n, transfer = verify_phrases(source, seq, segments, fit, target_words)
        require(
            trace["complete"] is True
            and out["composition"]
            == dict(
                emitting_edges=n,
                silent_edges=len(segments) - n,
                different_witness_spelling=transfer,
            ),
            "Complete path or transfer summary differs",
        )
        require((n > 0) == bool(seq), "Empty output vs emitting phrases")
        kind = "multiple_phrases" if n > 1 else ("single_phrase" if n else "empty")
    return dict(
        png=out["png"],
        text=out["text"],
        stop=out["stop"],
        length=out["length"],
        status=status,
        composition=kind,
        ambiguous_ink=out["ambiguous_ink"],
        training_id=trace["training_id"],
        verbatim_train=out["verbatim_train"],
        different_witness_spelling=transfer,
    ), seq


def relay_outputs(split, prefix, roster, panel_rows):
    from scripts.write_tla_glossary import OPTIONS, TAG

    cue_root = ROOT / "references/evidence/tla_lexical_cue_release"
    census = json.loads(checked(cue_root / "census.json", CUE_CENSUS))
    fn = split + ".cues.jsonl.gz"
    cues = {
        r["id"]: r
        for r in map(
            json.loads,
            gzip.decompress(checked(cue_root / fn, census["files"][fn])).splitlines(),
        )
    }
    plan = audit.read(RELAY / "plan.json")["cases"][split]
    replies = audit.read(RELAY / (prefix + "emissions.json"))["cases"]
    pixels = png_bank(RELAY / (prefix + "pixels.zip"))
    stored = {canon(r.target_text) for r in data.train()}
    with ZipFile(RELAY / "raw.zip") as raw, ZipFile(
        RELAY / "requests.zip"
    ) as committed:
        for ident, p, r in zip(roster["panel"][split], plan, replies, strict=True):
            row = panel_rows[ident]
            out = r["arms"]["relay"]
            require(
                r["id"] == ident == p["id"]
                and r["component"] == row["component"]
                and r["source_png"]
                == row["source"]
                == p["source_png"]
                == cues[ident]["source"]
                and set(r["arms"]) == {"relay"}
                and p["cues"] == cues[ident]["context"],
                "Incorrect relay case, source or glossary",
            )
            request = raw.read(out["request_member"])
            encoded = raw.read(out["utf8_member"])
            http = raw.read(out["http_member"])
            for k, b in (("request", request), ("utf8", encoded), ("http", http)):
                require(out[k + "_sha256"] == sha256(b).hexdigest(), "Unbound raw " + k)
            require(
                request == committed.read(p["request_member"])
                and p["request_sha256"] == out["request_sha256"],
                "Different precommitted request",
            )
            payload = json.loads(request)
            expected = (
                USER_PREFIX
                + "\n"
                + json.dumps(p["cues"], ensure_ascii=False, separators=(",", ":"))
            )
            require(
                payload["model"] == TAG
                and payload["options"] == OPTIONS
                and payload["messages"]
                == [
                    dict(role="system", content=SYSTEM),
                    dict(role="user", content=expected),
                ],
                "Unregistered relay payload",
            )
            text = encoded.decode()
            fields = raw_fields(http)
            end = (
                {"stop": "eos", "length": "cap"}.get(fields["done_reason"], "failed")
                if out["status"] == "ok"
                else "failed"
            )
            require(
                fields["text"] == text == out["text"]
                and out["stop"] == end
                and render(text) == pixels[out["png"]],
                "Wrong relay answer or ending",
            )
            row["arms"]["relay"] = dict(
                text=text,
                stop=end,
                status=out["status"],
                png=out["png"],
                composition="relay",
                verbatim_train=canon(text) in stored,
                request_member=out["request_member"],
            )
    return pixels


def run(native_sha, relay_sha):
    checked(data.RECEIPT, DATA_SHA)
    roster = json.loads(checked(PUB / "reservation.json", RESERVATION_SHA))
    seals = pin(NATIVE, native_sha), pin(RELAY, relay_sha)
    require(
        all(data.upstream.REQUIRED <= s["files"].keys() for s in seals)
        and seals[0]["bindings"][str((PUB / "reservation.json").relative_to(ROOT))]
        == RESERVATION_SHA,
        "Unbound native roster",
    )
    both = dict(
        freeze_path=NATIVE / "freeze.json",
        freeze_sha256=native_sha,
        relay_path=RELAY / "freeze.json",
        relay_sha256=relay_sha,
    )
    data.authenticate(**both)
    shared = ROOT / "models/tla_phrase_writer/shared.json.gz"
    require(
        seals[0]["bindings"][str(shared.relative_to(ROOT))] == audit.hashfile(shared),
        "Unbound native word inventory",
    )
    with gzip.open(shared, "rt") as stream:
        target_words = tuple(map(tuple, json.load(stream)["target_words"]))
    fit, stored = fit_inventory()
    grouped = {}
    surfaces = {}
    originals = {}
    panel_rows = {}
    for sp, prefix in SPLITS.items():
        grouped[sp] = []
        surfaces[sp] = {}
        pixels = png_bank(NATIVE / (prefix + "pixels.zip"))
        emissions = audit.read(NATIVE / (prefix + "emissions.json"))["cases"]
        by_id = {r["id"]: r for r in emissions}
        require(len(by_id) == len(emissions), "Duplicate source in native release")
        selected = set(roster["panel"][sp])
        for r, src, f in zip(
            roster["cases"][sp], data.inputs(sp), emissions, strict=True
        ):
            require(
                f["id"] == src.id == r["id"]
                and f["component"] == src.component == r["component"]
                and f["source"] == r["source"]
                and pixels[f["source"]] == src.png
                and decode(src.png) == src.source
                and f["donor_id"] == r["donor_id"]
                and set(f["arms"]) == set(ARMS),
                "Native case or source mismatch",
            )
            donor = by_id[r["donor_id"]]
            require(
                f["arms"]["exchanged"] == donor["arms"]["context"]
                and donor["component"] != src.component,
                "Exchange differs from frozen donor",
            )
            row = dict(**r, split=sp, panel=src.id in selected, arms={})
            seqs = {}
            for arm in ARMS[:3]:
                row["arms"][arm], seqs[arm] = inspect_native(
                    f["arms"][arm], src.source, pixels, fit, stored, target_words
                )
            grouped[sp].append(row)
            surfaces[sp][src.id] = seqs
            if row["panel"]:
                panel_rows[src.id] = row
                for k in {f["source"]} | {v["png"] for v in f["arms"].values()}:
                    originals[k] = pixels[k]
        indexed = {r["id"]: r for r in grouped[sp]}
        for r in grouped[sp]:
            r["arms"]["exchanged"] = dict(indexed[r["donor_id"]]["arms"]["context"])
            surfaces[sp][r["id"]]["exchanged"] = surfaces[sp][r["donor_id"]]["context"]
        rpng = relay_outputs(sp, prefix, roster, panel_rows)
        for ident in selected:
            k = panel_rows[ident]["arms"]["relay"]["png"]
            originals[k] = rpng[k]
    # Both split releases and every witness have authenticated before this first German reference call.
    counts = {}
    files = {}
    for sp in SPLITS:
        for row, ref in zip(grouped[sp], data.references(sp, **both), strict=True):
            require(row["id"] == ref.id, "Incorrect German reference order")
            targets, entries = target_readings(ref, original)
            row["references"] = [
                dict(
                    id=e["id"], text=e["target_text"], row=e["row"], corpus=e["corpus"]
                )
                for e in entries
            ]
            row["reference_count"] = len(targets)
            row["stored_target"] = any(t in stored for t in targets)
            for arm in ARMS:
                v = row["arms"][arm]
                v["exact"] = (
                    v["stop"] == "eos" and surfaces[sp][row["id"]][arm] in targets
                )
            if row["panel"]:
                v = row["arms"]["relay"]
                v["exact_reading"] = v["stop"] == "eos" and canon(v["text"]) in {
                    canon(e["text"]) for e in row["references"]
                }
        counts[sp] = exact_counts(grouped[sp])
        f = sp + ".scores.jsonl.gz"
        audit.save(PUB / f, gzip_jsonl(grouped[sp]))
        files[f] = audit.hashfile(PUB / f)
    audit.save(
        PUB / "exact.json",
        audit.encode(
            dict(
                native=native_sha,
                relay=relay_sha,
                reservation=RESERVATION_SHA,
                data=DATA_SHA,
                splits=counts,
                files=files,
            )
        ),
    )
    reading.mask(
        list(panel_rows.values()), originals, audit.hashfile(PUB / "exact.json")
    )


def exact_counts(rows):
    result = dict(
        n=len(rows),
        components=len({r["component"] for r in rows}),
        references=sum(r["reference_count"] for r in rows),
        attached=sum(len(r["references"]) for r in rows),
        with_stored_target=sum(r["stored_target"] for r in rows),
        arms={},
    )
    for arm in ARMS:
        vals = [r["arms"][arm] for r in rows]
        result["arms"][arm] = dict(
            exact=sum(v["exact"] for v in vals),
            stops=Counter(v["stop"] for v in vals),
            status=Counter(v["status"] for v in vals),
            composition=Counter(v["composition"] for v in vals),
            stored=sum(v["verbatim_train"] for v in vals),
            new_nonempty=sum(
                not v["verbatim_train"] and v["stop"] != "empty" for v in vals
            ),
            exact_new=sum(v["exact"] and not v["verbatim_train"] for v in vals),
            exact_stored=sum(v["exact"] and v["verbatim_train"] for v in vals),
            different_witness_spelling=sum(
                v["different_witness_spelling"] for v in vals
            ),
            lines_with_different_witness_spelling=sum(
                v["different_witness_spelling"] > 0 for v in vals
            ),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "relay"):
        p.add_argument("--" + k + "-sha256", required=True)
    opt = p.parse_args()
    run(opt.native_sha256, opt.relay_sha256)
