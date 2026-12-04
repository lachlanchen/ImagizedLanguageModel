"""Authenticate the joint TLA native and comparator releases before reading reference translations."""

import argparse
from collections import Counter
from hashlib import sha256
import gzip
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts import assess_visual_usage as a
from scripts.reserve_tla_translation import (
    DATA,
    PROTOCOL,
    PROTOCOL_SHA,
    PUB,
    ROOT,
    SPLITS,
    checked,
    decode,
    select,
)

NATIVE = ROOT / "references/evidence/tla_translation"
QWEN = ROOT / "references/evidence/tla_qwen_translation"
ARMS = ("learned", "nearest", "shuffled", "exchanged")
require = a.require


def pin(root, external):
    f = root / "freeze.json"
    seal = json.loads(checked(f, external))
    for base, group in ((root, "files"), (ROOT, "bindings")):
        for name, digest in seal.get(group, {}).items():
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and a.hashfile(base / name) == digest,
                "Digest mismatch " + name,
            )
    return seal


def png_bank(path):
    with ZipFile(path) as archive:
        bank = {}
        for member in archive.infolist():
            raw = archive.read(member)
            h = sha256(raw).hexdigest()
            require(
                member.filename == h + ".png" and h not in bank, "Invalid PNG address"
            )
            with Image.open(BytesIO(raw)) as im:
                require(im.format == "PNG", "Non-PNG content")
                im.load()
            bank[h] = raw
        return bank


def nested(seq):
    return tuple(map(tuple, seq))


def text_readback(words, readings):
    text = []
    ambiguous = {}
    for word in words:
        chars = []
        for k in word:
            vals = readings[k]
            require(len(vals) > 0, "Unidentified FIT tile")
            chars.append(vals[0])
            if len(vals) > 1:
                ambiguous[k] = list(vals)
        text.append("".join(chars))
    return " ".join(text), ambiguous


def ngrams(seq, n):
    return zip(*(seq[i:] for i in range(n)))


def fit_data(data):
    by_id = {}
    stored = set()
    four = set()
    for r in data.train():
        seq = nested(r.target)
        require(
            r.id not in by_id and nested(data.render_known(r.target_text)) == seq,
            "TRAIN target readback",
        )
        by_id[r.id] = (seq, r.component)
        stored.add(seq)
        four.update(ngrams(r.target_text.split(), 4))
    return by_id, stored, four


def check_native(split, prefix, cases, roster, train, stored, data):
    pixels = png_bank(NATIVE / (prefix + "pixels.zip"))
    by_id = {c["id"]: c for c in cases}
    require(len(by_id) == len(cases) == 64, "Invalid frozen cohort")
    for c, r, s in zip(cases, roster["cases"], data.inputs(split), strict=True):
        require(
            c["id"] == r["id"] == s.id
            and c["source"] == r["source"]
            and pixels[c["source"]] == s.png
            and decode(s.png) == s.source
            and c["donor_id"] == r["donor_id"]
            and set(c["arms"]) == set(ARMS),
            "Frozen enrollment mismatch",
        )
        for arm in ARMS:
            v = c["arms"][arm]
            words = decode(pixels[v["png"]])
            require(
                v["mode"]
                == {
                    "learned": "edited",
                    "exchanged": "edited",
                    "nearest": "retrieval",
                    "shuffled": "shuffled",
                }[arm]
                and v["stop"] == "end_of_template"
                and v["status"] in ("edited", "retrieved", "fallback"),
                "Unknown termination or action",
            )
            require(
                v["length"] == sum(map(len, words)) + max(0, len(words) - 1)
                and v["verbatim_train"] == (words in stored),
                "Length or membership mismatch",
            )
            base = train[v["training_id"]][0]
            require(
                decode(pixels[v["base_png"]]) == base,
                "Retrieval addresses incorrect training gloss",
            )
            require(
                v["changed"] == (words != base), "Changed flag disagrees with output"
            )
            if arm == "nearest" or v["status"] in ("retrieved", "fallback"):
                require(base == words, "Intact retrieval or fallback altered")
            if v["status"] == "edited":
                left, right = v["trace"]["target_old"]
                new = nested(v["trace"]["replacement"])
                require(
                    0 <= left <= right <= len(base)
                    and words == base[:left] + new + base[right:],
                    "Edit trace does not reconstruct native gloss",
                )
        near = c["arms"]["nearest"]
        require(
            all(
                c["arms"][arm]["base_png"] == near["png"]
                and c["arms"][arm]["training_id"] == near["training_id"]
                for arm in ("learned", "shuffled")
            ),
            "Edited arms use different retrieval",
        )
        donor = by_id[r["donor_id"]]["arms"]["learned"]
        exchanged = c["arms"]["exchanged"]
        require(
            all(exchanged[key] == val for key, val in donor.items()),
            "Changed donor output",
        )
    return pixels


def gzip_jsonl(rows):
    return gzip.compress(
        b"".join(
            (
                json.dumps(
                    v, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            ).encode()
            for v in rows
        ),
        mtime=0,
    )


def classify_formula(entries, training):
    eligible = [
        row["target_text"].split()
        for row in entries
        if len(row["target_text"].split()) >= 4
    ]
    if not eligible:
        return "all_short"
    return (
        "match"
        if any(gram in training for words in eligible for gram in ngrams(words, 4))
        else "no_match"
    )


def target_readings(ref, data):
    alts = {nested(words) for words in ref.alternatives}
    entries = ref.entries
    require(
        alts and alts == {nested(e["target"]) for e in entries},
        "Missing attested physical alternative",
    )
    for e in entries:
        require(
            nested(data.render_known(e["target_text"])) == nested(e["target"]),
            "Original German disagrees with tiles",
        )
    return alts, entries


def evaluate(native_sha, qwen_sha):
    from scripts.etym import tla_translation_data as data
    from scripts.compare_qwen_pictured_translation import render as render_qwen

    checked(PROTOCOL, PROTOCOL_SHA)
    native = pin(NATIVE, native_sha)
    qwen = pin(QWEN, qwen_sha)
    expected = {
        "emissions.json",
        "test_emissions.json",
        "pixels.zip",
        "test_pixels.zip",
    }
    require(
        expected <= native["files"].keys()
        and {"responses.json", "pixels.zip", "raw.zip"} <= qwen["files"].keys(),
        "Both full releases required",
    )
    train, stored, four = fit_data(data)
    readings = data.readings()
    rosters = {}
    cases = {}
    pixels = {}
    for split, prefix in SPLITS.items():
        rp = PUB / (prefix + "reservation.json")
        rosters[split] = a.read(rp)
        require(
            rosters[split]["protocol_sha256"] == PROTOCOL_SHA
            and a.hashfile(rp) in native["bindings"].values(),
            "Release lacks signed panel",
        )
        require(
            qwen["reservations"][split] == a.hashfile(rp)
            and qwen["preparation_sha256"]
            == rosters[split]["preparation_sha256"]
            == a.hashfile(DATA / "preparation.json"),
            "Comparator and student use different source rosters",
        )
        cases[split] = a.read(NATIVE / (prefix + "emissions.json"))["cases"]
        pixels[split] = check_native(
            split, prefix, cases[split], rosters[split], train, stored, data
        )
    expected_panel = {
        (sp, r["id"]): r["source"] for sp, p in rosters.items() for r in p["panel"]
    }
    qbank = png_bank(QWEN / "pixels.zip")
    received = a.read(QWEN / "responses.json")["cases"]
    qrows = {(v["split"], v["id"]): v for v in received}
    require(
        len(qrows) == len(received) and qrows.keys() == expected_panel.keys(),
        "Qwen enrollment differs",
    )
    with ZipFile(QWEN / "raw.zip") as z:
        for addr, v in qrows.items():
            require(
                v["source"] == expected_panel[addr]
                and qbank[v["source"]] == pixels[addr[0]][v["source"]]
                and v["png"] in qbank
                and v["stop"] in ("eos", "cap", "failed"),
                "Comparator reply/source missing",
            )
            require(
                z.read(v["utf8_member"]) == v["text"].encode()
                and sha256(v["text"].encode()).hexdigest() == v["utf8_sha256"]
                and sha256(z.read(v["http_member"])).hexdigest() == v["http_sha256"]
                and qbank[v["png"]] == render_qwen(v["text"]),
                "Qwen reading differs from original bytes",
            )
    records = {}
    raw = {}
    for split, rows in cases.items():
        panel = {r["id"] for r in rosters[split]["panel"]}
        changed = [
            r
            for r in rows
            if r["arms"]["learned"]["changed"]
            and all(
                bool(decode(pixels[split][r["arms"][arm]["png"]]))
                for arm in ("learned", "nearest")
            )
        ]
        diagnostic = {r["id"] for r in select(changed, split, "tla-changed-v1", 12)}
        refs = data.references(
            split, freeze_path=NATIVE / "freeze.json", freeze_sha256=native_sha
        )
        ledger = []
        for c, ref in zip(rows, refs, strict=True):
            require(c["id"] == ref.id, "Reference order mismatch")
            alt, entries = target_readings(ref, data)
            r = dict(
                id=c["id"],
                component=c["component"],
                split=split,
                source=c["source"],
                donor_id=c["donor_id"],
                references=[
                    dict(
                        id=e["id"],
                        corpus=e["corpus"],
                        row=e["row"],
                        text=e["target_text"],
                    )
                    for e in entries
                ],
                distinct_targets=len(alt),
                any_target_stored=bool(stored.intersection(alt)),
                formula=classify_formula(entries, four),
                primary_sample=c["id"] in panel,
                changed_sample=c["id"] in diagnostic,
                arms={},
            )
            for arm, v in c["arms"].items():
                seq = decode(pixels[split][v["png"]])
                text, aliases = text_readback(seq, readings)
                require(
                    (not seq and not text) or nested(data.render_known(text)) == seq,
                    "German answer readback failed",
                )
                r["arms"][arm] = dict(
                    png=v["png"],
                    text=text,
                    aliases=aliases,
                    status=v["status"],
                    stop=v["stop"],
                    length=v["length"],
                    changed=v["changed"],
                    stored=seq in stored,
                    exact=bool(seq and v["stop"] == "end_of_template" and seq in alt),
                    training_id=v["training_id"],
                    reason=v["trace"].get("reason"),
                )
            if r["primary_sample"]:
                v = qrows[split, c["id"]]
                r["arms"]["qwen"] = dict(
                    png=v["png"], text=v["text"], stop=v["stop"], status=v["stop"]
                )
            ledger.append(r)
        records[split] = ledger
        raw.update(pixels[split])
    for sp, rows in records.items():
        a.save(PUB / (sp + ".exact.jsonl.gz"), gzip_jsonl(rows))
    overview = {}
    for sp, rows in records.items():
        counts = {}
        for arm in ARMS:
            arm_counts = Counter()
            for r in rows:
                v = r["arms"][arm]
                arm_counts.update(
                    dict(
                        sources=1,
                        exact=int(v["exact"]),
                        stored=int(v["stored"]),
                        new_surface=int(not v["stored"]),
                        exact_stored=int(v["exact"] and v["stored"]),
                        exact_new=int(v["exact"] and not v["stored"]),
                        changed=int(v["changed"]),
                        changed_exact=int(v["changed"] and v["exact"]),
                        eligible=int(bool(v["text"].strip())),
                        ended=int(v["stop"] == "end_of_template"),
                    )
                )
            counts[arm] = dict(
                arm_counts, status=dict(Counter(r["arms"][arm]["status"] for r in rows))
            )
        overview[sp] = dict(
            counts=counts,
            sources=len(rows),
            alternative_entries=sum(len(r["references"]) for r in rows),
            distinct_alternatives_by_source=sum(r["distinct_targets"] for r in rows),
            target_stored_sources=sum(r["any_target_stored"] for r in rows),
            formula={
                val: dict(
                    sources=len(sub),
                    learned_exact=sum(x["arms"]["learned"]["exact"] for x in sub),
                    nearest_exact=sum(x["arms"]["nearest"]["exact"] for x in sub),
                )
                for val in sorted({r["formula"] for r in rows})
                if (sub := [r for r in rows if r["formula"] == val])
            },
            changed_panel=sum(r["changed_sample"] for r in rows),
            representative=sum(r["primary_sample"] for r in rows),
        )
    a.save(
        PUB / "exact.json",
        a.encode(
            dict(
                native_sha256=native_sha,
                qwen_sha256=qwen_sha,
                cohorts=overview,
                ledgers={
                    sp: a.hashfile(PUB / (sp + ".exact.jsonl.gz")) for sp in records
                },
            )
        ),
    )
    return records, raw | qbank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--qwen-sha256", required=True)
    args = parser.parse_args()
    evaluate(args.freeze_sha256, args.qwen_sha256)
