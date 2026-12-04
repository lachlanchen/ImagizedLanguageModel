"""Authenticate both source-only releases before joining German references and masking."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
import secrets
from zipfile import ZipFile

from scripts import assess_visual_usage as audit
from scripts.compare_qwen_pictured_translation import render
from scripts.etym import (
    tla_glossary_translation_data as data,
    tla_translation_data as native,
)
from scripts.review_tla_translation import CREDIT, ROLES, RUBRIC, canon, zip_bytes
from scripts.review_visual_usage import h
from scripts.score_tla_translation import gzip_jsonl, pin, png_bank, target_readings
from scripts.reserve_tla_glossary_assessment import (
    ARMS,
    NATIVE,
    PUB,
    QWEN,
    ROOT,
    SPLITS,
    checked,
    compact,
    decode,
    require,
)

PRIVATE = ROOT / "artifacts/masked_egyptian_reading/packet_02"
USER_PREFIX = (
    "Wörterbuchangaben in Bildreihenfolge (Wortposition, mögliche deutsche Lesungen)"
)
SYSTEM = (
    "Übersetze den abgebildeten altägyptischen Satz vollständig ins Deutsche. Die nummerierten Wörterbuchangaben "
    "sind mögliche Lesungen. Prüfe sie am Bild. Gib ausschließlich die deutsche Übersetzung aus."
)


def verify_request(raw, cues, source):
    obj = json.loads(raw)
    sys, msg = obj["messages"]
    require(
        sys == {"role": "system", "content": SYSTEM}
        and msg["role"] == "user"
        and msg["content"] == USER_PREFIX + "\n" + compact(cues).decode()
        and len(msg["images"]) == 1
        and base64.b64decode(msg["images"][0], validate=True) == source,
        "Request differs from registered recipient or glossary",
    )
    require(
        obj["options"]["temperature"] == 0
        and obj["options"]["num_predict"] == 128
        and obj["options"]["seed"] == 20261212,
        "Writer options differ",
    )


def verify_response(arm, raw_zip, pixels, recipient, cues):
    req, body, utf8 = [
        raw_zip.read(arm[k + "_member"]) for k in ("request", "http", "utf8")
    ]
    for name, raw in (("request", req), ("http", body), ("utf8", utf8)):
        require(
            sha256(raw).hexdigest() == arm[name + "_sha256"],
            "Wrong raw " + name + " member",
        )
    verify_request(req, cues, recipient)
    text = utf8.decode()
    require(
        text == arm["text"] and render(text) == pixels[arm["png"]],
        "Answer bytes or rendering disagree",
    )
    if arm["stop"] in ("eos", "cap"):
        http = json.loads(body)
        require(
            arm["status"] == "ok"
            and http["message"]["content"] == text
            and http["done"] is True
            and http["done_reason"] == {"eos": "stop", "cap": "length"}[arm["stop"]],
            "Terminal status or text disagrees with model response",
        )
    else:
        require(arm["stop"] == "failed", "Unknown termination")
        if arm["status"] == "ok":
            require(
                json.loads(body).get("done_reason") not in ("length", "stop"),
                "Unjustified failure",
            )
        if not body:
            require(text == "", "Text without response bytes")
    return dict(
        text=text,
        png=arm["png"],
        stop=arm["stop"],
        utf8_sha256=arm["utf8_sha256"],
        request_member=arm["request_member"],
        http_member=arm["http_member"],
    )


def authenticate(native_sha, qwen_sha, reserved_sha):
    reservation_row = json.loads(checked(PUB / "reservation.json", reserved_sha))
    require(reservation_row["qualified"], "Panel did not qualify")
    native_seal = pin(NATIVE, native_sha)
    qwen_seal = pin(QWEN, qwen_sha)
    for seal in (native_seal, qwen_seal):
        require(data.REQUIRED <= seal["files"].keys(), "Incomplete two-split freeze")
    require(
        qwen_seal["bindings"][str((NATIVE / "freeze.json").relative_to(ROOT))]
        == native_sha,
        "Qwen release does not bind the native release",
    )
    require(
        native_seal["files"]["census.json"] == reservation_row["census_sha256"]
        and all(
            native_seal["files"][k] == v
            for k, v in reservation_row["cue_files"].items()
        ),
        "Native release census differs from reservation",
    )
    require(
        qwen_seal["bindings"][str((PUB / "reservation.json").relative_to(ROOT))]
        == reserved_sha,
        "Qwen release does not bind the prior independent reservation",
    )
    data.authenticate(QWEN / "freeze.json", qwen_sha)
    plan = audit.read(NATIVE / "plan.json")["cases"]
    release_plan = audit.read(QWEN / "plan.json")
    require(
        release_plan["cases"] == plan
        and release_plan["bindings"] == qwen_seal["bindings"],
        "Qwen plan differs from selected native cases",
    )
    calls = {(c["split"], c["id"], c["arm"]): c for c in release_plan["calls"]}
    require(
        len(calls) == len(release_plan["calls"]) == 128,
        "Incomplete or duplicated request plan",
    )
    fit = {s.id: s for s in native.train()}
    stored = {canon(s.target_text) for s in fit.values()}
    rows = []
    original = {}
    with ZipFile(QWEN / "raw.zip") as raw:
        require(
            len(raw.namelist()) == len(set(raw.namelist())),
            "Ambiguous raw archive member",
        )
        for sp, prefix in SPLITS.items():
            npng = png_bank(NATIVE / (prefix + "pixels.zip"))
            qpng = png_bank(QWEN / (prefix + "pixels.zip"))
            nep = audit.read(NATIVE / (prefix + "emissions.json"))["cases"]
            qep = audit.read(QWEN / (prefix + "emissions.json"))["cases"]
            for item, p, nr, qr in zip(
                reservation_row["cases"][sp], plan[sp], nep, qep, strict=True
            ):
                require(
                    all(
                        p[k] == item[k]
                        for k in ("id", "component", "source", "donor_id", "cues")
                    )
                    and nr["id"] == qr["id"] == item["id"]
                    and nr["component"] == qr["component"] == item["component"]
                    and nr["source"] == qr["source_png"] == item["source"]
                    and set(qr["arms"]) == set(ARMS[:-1])
                    and set(nr["arms"]) == {"nearest"},
                    "Panel/source/choice mismatch",
                )
                source = npng[nr["source"]]
                require(
                    qpng[qr["source_png"]] == source, "Qwen recipient image mismatch"
                )
                original[item["source"]] = source
                arms = {}
                for arm in ARMS[:-1]:
                    out = qr["arms"][arm]
                    call = calls[sp, item["id"], arm]
                    require(
                        call["request_member"] == out["request_member"]
                        and call["request_sha256"] == out["request_sha256"],
                        "Request is not the prospectively planned call",
                    )
                    if arm == "exchanged":
                        require(
                            out["donor_id"] == item["donor_id"], "Unregistered donor"
                        )
                    arms[arm] = verify_response(
                        out, raw, qpng, source, item["cues"][arm]
                    )
                n = nr["arms"]["nearest"]
                tr = fit[n["training_id"]]
                blob = npng[n["png"]]
                require(
                    n["stop"] == "end_of_template"
                    and n["text"] == tr.target_text
                    and decode(blob) == tr.target
                    and native.render_png(tr.target_text) == blob
                    and n["length"] == sum(map(len, tr.target)) + len(tr.target) - 1,
                    "Nearest is not intact addressed FIT German",
                )
                arms["nearest"] = dict(
                    text=tr.target_text, png=n["png"], stop=n["stop"], training_id=tr.id
                )
                for arm, out in arms.items():
                    out["stored_fit_wording"] = canon(out["text"]) in stored
                    original[out["png"]] = (npng if arm == "nearest" else qpng)[
                        out["png"]
                    ]
                rows.append(
                    {
                        **{
                            k: item[k]
                            for k in (
                                "id",
                                "component",
                                "source",
                                "split",
                                "corpus",
                                "row",
                            )
                        },
                        "arms": arms,
                    }
                )
    require(len(rows) == 32 and len({r["id"] for r in rows}) == 32, "Incorrect panel")
    return rows, original


def mask_cards(rows, images, seed):
    cards, key, members = [], {}, {}

    def put(raw):
        digest = sha256(raw).hexdigest()
        members[digest + ".png"] = raw
        return digest

    for row in rows:
        source = put(images[row["source"]])
        refs = [
            dict(text=t, png=put(render(t)))
            for t in dict.fromkeys(canon(e["text"]) for e in row["references"])
        ]
        groups = defaultdict(list)
        for arm in ARMS:
            groups[canon(row["arms"][arm]["text"])].append(arm)
        for text, arms in groups.items():
            ident = h(seed, row["id"], text)
            require(ident not in key, "Repeated opaque ID")
            key[ident] = dict(id=row["id"], arms=arms)
            cards.append(
                dict(
                    id=ident,
                    source_png=source,
                    answer=text,
                    answer_png=put(render(text)),
                    references=refs,
                )
            )
    return sorted(cards, key=lambda c: c["id"]), key, members


def prepare(native_sha, qwen_sha, reserved_sha):
    rows, images = authenticate(native_sha, qwen_sha, reserved_sha)
    grouped = {r["id"]: r for r in rows}
    for sp in SPLITS:
        enrolled = {r["id"] for r in rows if r["split"] == sp}
        joined = set()
        for ref in data.references(
            sp, freeze_path=QWEN / "freeze.json", freeze_sha256=qwen_sha
        ):
            if ref.id not in enrolled:
                continue
            require(ref.id not in joined, "Duplicate attached source")
            joined.add(ref.id)
            _, entries = target_readings(ref, native)
            grouped[ref.id]["references"] = [
                dict(
                    text=e["target_text"], id=e["id"], corpus=e["corpus"], row=e["row"]
                )
                for e in entries
            ]
        require(joined == enrolled, "Missing source references")
    audit.save(PUB / "records.jsonl.gz", gzip_jsonl(rows))
    packet_hashes = {}
    all_ids = set()
    for role in ROLES:
        seed = PRIVATE / "keys" / (role + ".seed")
        if not seed.exists():
            audit.save(seed, secrets.token_bytes(32))
            seed.chmod(0o600)
        cards, key, members = mask_cards(rows, images, seed.read_bytes())
        require(all_ids.isdisjoint(key), "Masks overlap")
        all_ids.update(key)
        path = PRIVATE / role
        audit.save(path / "images.zip", zip_bytes(members))
        packet = dict(
            cards=cards,
            rubric=RUBRIC,
            credit=CREDIT,
            images_sha256=audit.hashfile(path / "images.zip"),
        )
        audit.save(path / "packet.json", audit.encode(packet))
        audit.save(PRIVATE / "keys" / (role + ".json"), audit.encode(key))
        packet_hashes[role] = dict(
            packet=audit.hashfile(path / "packet.json"),
            key=audit.hashfile(PRIVATE / "keys" / (role + ".json")),
            cards=len(cards),
            images=packet["images_sha256"],
        )
    seal = dict(
        native_sha256=native_sha,
        qwen_sha256=qwen_sha,
        reservation_sha256=reserved_sha,
        records=audit.hashfile(PUB / "records.jsonl.gz"),
        packets=packet_hashes,
    )
    audit.save(PUB / "packets.json", audit.encode(seal))
    print(json.dumps(packet_hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "qwen", "reservation"):
        p.add_argument("--" + k + "-sha256", required=True)
    opt = p.parse_args()
    prepare(opt.native_sha256, opt.qwen_sha256, opt.reservation_sha256)
