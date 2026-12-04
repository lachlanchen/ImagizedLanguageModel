"""Independent page, original-source and preinference wire replay for unlisted heads."""

import argparse
import base64
from collections import Counter
from pathlib import Path
import json
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, require, save
from scripts.etym import affix_definition_data as old
from scripts.etym import unlisted_head_data as source
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    file_sha,
    read_rows,
    sha,
)
from scripts.score_derivative_heads import ROOT, first_senses, verified
from scripts.verify_unlisted_head_selection import OUT

ANALYSIS = ROOT / "unlisted_head_analysis"
PAGES = ROOT / "unlisted_head_pages"
QWEN = ROOT / "unlisted_head_qwen"
ANALYSIS_PIN = "a5dbf90f01b4c82d8f69b7ddade5f338b16d31bc165dfb0a1f28994bc238f162"
PAGES_PIN = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"
HEAD_PROMPT = "The image shows an English word. Give a brief, complete English dictionary definition of the word. Give only the definition."
PAGE_PROMPT = "The image shows four rows: a derived English word, its base word, its affix, and a definition of the base. Give a brief, complete English dictionary definition of the derived word. Give only the definition."


def check_requests(plan_pin):
    verified(ANALYSIS / "freeze.json", ANALYSIS_PIN)
    pages_receipt = verified(PAGES / "freeze.json", PAGES_PIN)
    require(
        pages_receipt["bindings"][str(ANALYSIS / "freeze.json")] == ANALYSIS_PIN,
        "Detached from optical release",
    )
    plan = verified(QWEN / "requests.json", plan_pin)
    require(
        plan["pages_sha256"] == PAGES_PIN
        and file_sha(QWEN / "requests.zip") == plan["requests_sha256"],
        "Wrong plan ancestry",
    )
    cases = read_rows(PAGES / "pages.jsonl.gz")
    predicted = read_rows(ANALYSIS / "analyses.jsonl.gz")
    original = [r for s in SPLITS for r in source.inputs(s)]
    attested = [r for s in SPLITS for r in source.attestations(s)]
    bases = {r["analysis"]["base"] for r in cases if r["page_png"]} | {
        r["base"] for r in attested
    }
    protected = {r["head"] for split in SPLITS for r in old.inputs(split)}
    if protected & bases:
        bindings = pages_receipt["bindings"]
        old.authenticate(
            bindings[str(old.NATIVE.relative_to(old.ROOT) / "freeze.json")],
            bindings[str(old.QWEN.relative_to(old.ROOT) / "freeze.json")],
        )
    senses = first_senses(bases)
    counts = Counter()
    sent = {}
    all_images = set()
    seen_members = set()
    with ZipFile(PAGES / "pixels.zip") as images, ZipFile(
        QWEN / "requests.zip"
    ) as wire:
        for r, analysis, src, t, q in zip(
            cases, predicted, original, attested, plan["cases"], strict=True
        ):
            require(
                all(
                    r[k] == analysis[k] == src[k] == t[k] == q[k]
                    for k in ("id", "ordinal", "group", "split")
                ),
                "Wrong head order",
            )
            require(
                all(r[k] == v for k, v in analysis.items()), "Optical record changed"
            )
            h = src["source"]
            require(
                q["head_png"] == r["head_png"] == h
                and images.read(h + ".png") == src["png"],
                "Wrong head pixels",
            )
            all_images.add(h + ".png")
            base = t["base"]
            entry = senses[base]
            require(
                [entry["address"]["pos"], entry["address"]["offset"]]
                == t["wordnet_base_first"],
                "Wrong attested base sense",
            )
            expected = ink.source(t["head"], base, t["affix"], entry["text"])
            require(
                sha(expected) == r["attested_page_png"]
                and images.read(sha(expected) + ".png") == expected,
                "Wrong attested page",
            )
            all_images.add(sha(expected) + ".png")
            page = r["page_png"]
            require(
                page == q["page_png"]
                and (page is not None) == (r["page_status"] == "ok"),
                "Page status differs",
            )
            if page:
                a = r["analysis"]
                first = senses[a["base"]]
                expected = ink.source(t["head"], a["base"], a["affix"], first["text"])
                require(
                    a["status"] == "ok"
                    and first == r["base_sense"]
                    and sha(expected) == page
                    and images.read(page + ".png") == expected,
                    "Wrong recovered page or first indexed sense",
                )
                all_images.add(page + ".png")
            for m in ("head", "page"):
                arm = q["arms"][m]
                fallback = m == "page" and page is None
                body = wire.read(arm["request_member"])
                req = json.loads(body)
                key = sha(body)
                require(
                    key == arm["request_sha256"]
                    and arm["head_fallback"] == fallback
                    and arm["reused"] == (key in sent),
                    "Invalid reuse or wire hash",
                )
                sent.setdefault(key, arm["physical_id"])
                require(sent[key] == arm["physical_id"], "Physical address changed")
                prompt = HEAD_PROMPT if m == "head" or fallback else PAGE_PROMPT
                src_bytes = (
                    src["png"]
                    if m == "head" or fallback
                    else images.read(page + ".png")
                )
                messages = [
                    dict(role="system", content=prompt),
                    dict(
                        role="user",
                        content="",
                        images=[base64.b64encode(src_bytes).decode()],
                    ),
                ]
                require(
                    req["messages"] == messages
                    and req["stream"] is False
                    and req["options"]
                    == dict(
                        temperature=0,
                        seed=20261212,
                        num_ctx=32768,
                        num_predict=256,
                        num_thread=2,
                    )
                    and req["model"] == plan["model"],
                    "Changed payload, settings or original pixels",
                )
                seen_members.add(arm["request_member"])
                counts["logical"] += 1
                counts["fallback"] += fallback
            counts["sources"] += 1
            counts["attested"] += 1
            counts["recovered"] += bool(page)
        require(
            sorted(wire.namelist()) == sorted(seen_members)
            and len(sent) == plan["physical_count"] == len(seen_members),
            "Extra or missing physical requests",
        )
        require(
            sorted(images.namelist()) == sorted(all_images),
            "Extra or missing page image",
        )
    result = dict(
        analysis_sha256=ANALYSIS_PIN,
        pages_sha256=PAGES_PIN,
        plan_sha256=plan_pin,
        reservation_sha256=source.RESERVATION_SHA256,
        physical=len(sent),
        counts=counts,
        sense_lookups=len(bases),
        requests_zip_sha256=plan["requests_sha256"],
        model=plan["model"],
        script_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "requests.json", encode(result))
    print(file_sha(OUT / "requests.json"), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_sha256")
    check_requests(parser.parse_args().plan_sha256)
