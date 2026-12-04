"""Trace the original matched clocks and check fixed printed-page witnesses after both ballots."""

import base64
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from io import BytesIO
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from scripts.etym import shuowen_codh_source as codh
from scripts.recount_seal_gloss_qwen import (
    NATIVE_PIN,
    QWEN_PIN,
    RESULT_PIN,
    RESERVE_PIN,
)

BASE = codh.ROOT / "references/evidence"
MEANING = BASE / "seal_gloss_meaning_assessment"
QWEN = BASE / "seal_gloss_qwen"
NATIVE = BASE / "shuowen_seal_gloss"
OUT = BASE / "seal_gloss_meaning_source"
CACHE = codh.ROOT / "artifacts/seal_gloss_meaning_source"
MEANING_SHA = "3f206a0bc4200f7c1a6bb34268b5acc7f2534e3ab567138a6c9a64a72c053038"
RECOUNT_SHA = "531b3d8ffd5bb90e4dd0aa43c43e105489d51e9d1bd441c665fb8d9ac9ebf2a7"
REV = "6553a350763ce4feca2c5d1cc2cad7e594dc2975"
TAR_SHA = "5e889134c91ffc7881af01202a975ae26cf26cf69befd5cc171cfcf82aa4011c"
ROLES = ("primary", "secondary")
ARMS = ("open_learned", "open_optical", "closed_learned", "qwen")
CATEGORIES = (
    "qwen_whole_after_literal_miss",
    "native_only_whole",
    "qwen_only_whole",
    "whole_disagreement",
)
# Read on the full page after enrollment, at the matched historical headings.
READINGS = {
    "TE00039_0192_1": (
        "5eb57abeb910f04b06de49033730ad1b06a849fa1819cfdc67a42326a07a96b2",
        "詞也",
        "The uncropped column continues 从口乙聲 and a description of breath leaving the mouth. The adjacent column to the left begins 告也.",
    ),
    "TE00039_0344_1": (
        "0934bb5b6a77a67c80e8193e8540e7b9a9c14651f28a0996457fe0ef5ed9de96",
        "至也",
        "The column continues with 見 and a phonetic analysis, then gives the smaller fanqie 七人切. The separate heading immediately to the right begins 召也. The phonetic graph in the print is retained in the crop; the transcription encodes it as 亲.",
    ),
}


def authenticated(path, pin):
    codh.checked_file(path, pin)
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, "rb") as f:
        return list(map(json.loads, f))


def verified(directory, pin):
    obj = authenticated(directory / "freeze.json", pin)
    for f, h in obj["files"].items():
        codh.checked_file(directory / f, h)
    for f, h in obj["bindings"].items():
        codh.checked_file(codh.ROOT / f, h)
    return obj


def page_witness(r, xu, jpeg, archive):
    name = r["source_image"]
    expected, opening, notes = READINGS[name]
    path = CACHE / (name + ".jpg")
    codh.checked_file(path, expected)
    http = json.loads((CACHE / (name + ".http.json")).read_bytes())
    codh.check(
        http["url"] == r["source_url"]
        and http["sha256"] == expected
        and http["status"] == 200,
        "Wrong original page",
    )
    member = "shuowen-" + REV + "/data/" + str(xu["id"]) + ".json"
    raw = archive.extractfile(member).read()
    entry = json.loads(raw)
    codh.check(
        entry["wordhead"] == r["head"] == xu["char"]
        and entry["explanation"] == xu["text"]
        and xu["text"].startswith(opening + "。"),
        "Wrong transcription address",
    )
    # Prior 24-page geometric calibration gives ~0.582 web pixels per CSV pixel.
    # Search a local neighborhood around the publisher address; do not use the annotation text.
    with Image.open(path) as image:
        gray = np.array(image.convert("L"))
        head = np.array(Image.open(BytesIO(jpeg)).convert("L"))
        x, y, w, h = (r[k] for k in ("x", "y", "width", "height"))
        left = max(0, round(x * 0.582) - 36)
        top = max(0, round(y * 0.582) - 36)
        window = gray[
            top : round((y + h) * 0.582) + 36, left : round((x + w) * 0.582) + 36
        ]
        choices = []
        for scale in np.arange(0.562, 0.604, 0.002):
            small = cv2.resize(
                head, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
            scores = cv2.matchTemplate(window, small, cv2.TM_CCOEFF_NORMED)
            _, score, _, (xx, yy) = cv2.minMaxLoc(scores)
            choices.append((score, left + xx, top + yy, small.shape[1], small.shape[0]))
        score, wx, wy, ww, wh = max(choices)
        codh.check(score > 0.9, "Unresolved crop placement")
        # Unretouched short quotation of the heading and the first two printed graphs below.
        page_box = [wx - 7, wy - 6, wx + ww + 7, wy + wh + 137]
        detail = OUT / (name + ".opening.png")
        image.crop(tuple(page_box)).save(detail)
        size = list(image.size)
    jpg = OUT / (name + ".head.jpg")
    jpg.write_bytes(jpeg)
    return dict(
        source_url=r["source_url"],
        page_image=name,
        original_response=http,
        web_page_width_height=size,
        publisher_xywh=[x, y, w, h],
        web_xywh=[wx, wy, ww, wh],
        grayscale_correlation=score,
        page_detail_xyxy=page_box,
        page_detail=detail.name,
        page_detail_sha256=codh.file_hash(detail),
        codh_member=r["id"],
        coordinate_csv_row_1based=r["row"],
        codh_table=r["coordinate"],
        publisher_page_record=r["page"],
        head_jpeg=jpg.name,
        head_jpeg_sha256=codh.digest(jpeg),
        head_rgb_sha256=r["pixel_sha256"],
        heading=r["head"],
        printed_opening=opening,
        reading_notes=notes,
        xu_id=xu["id"],
        xu_explanation=xu["text"],
        transcription_member=member,
        transcription_sha256=codh.digest(raw),
        transcription_url="https://github.com/shuowenjiezi/shuowen/blob/"
        + REV
        + "/data/"
        + str(xu["id"])
        + ".json",
    )


def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    seal = authenticated(MEANING / "result.json", MEANING_SHA)
    for f, h in seal["files"].items():
        codh.checked_file(MEANING / f, h)
    recount = authenticated(MEANING / "recount.json", RECOUNT_SHA)
    codh.check(recount["result"] == MEANING_SHA, "Wrong independent tally")
    votes = rows(MEANING / "judgments.jsonl.gz")
    v = {(r["id"], r["reviewer"], r["arm"]): r for r in votes}
    native = verified(NATIVE, NATIVE_PIN)
    verified(QWEN, QWEN_PIN)
    cost = authenticated(BASE / "seal_gloss_cost/result.json", RESULT_PIN)
    pairpath = BASE / "seal_gloss_cost/pairs.jsonl.gz"
    codh.checked_file(pairpath, cost["pairs_sha256"])
    roster = authenticated(QWEN / "reservation.json", RESERVE_PIN)["cases"]
    response = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    stats = json.loads((QWEN / "cost.json").read_bytes())
    groups = {r["group"] for r in roster}
    codh.check(
        len(roster) == len(groups) == 48 and len(v) == len(votes) == 384,
        "Repeated records",
    )
    physical = {r["id"]: r for r in codh.sources()}
    xu = {r["id"]: r for r in codh.xu_entries()}
    pools = {
        s: {
            r["id"]: (j, r)
            for j, r in enumerate(rows(NATIVE / (s + ".emissions.jsonl.gz")))
        }
        for s in ("dev", "test")
    }
    clocks = []
    first = {}
    counts = Counter()
    specimens = {}
    system_prompt = json.loads((QWEN / "plan.json").read_bytes())["system"]
    head_scope = defaultdict(Counter)
    tar = codh.ARCHIVE.parent / "shuowen-6553a350.tgz"
    codh.checked_file(tar, TAR_SHA)
    with ExitStack() as stack:
        fetch_crop = stack.enter_context(codh.crop_archive())
        upstream = stack.enter_context(tarfile.open(tar))
        raw = stack.enter_context(ZipFile(QWEN / "raw.zip"))
        images = {
            s: stack.enter_context(ZipFile(NATIVE / (s + ".pixels.zip"))) for s in pools
        }
        for ordinal, (r, q, p, timing) in enumerate(
            zip(roster, response, rows(pairpath), stats["cases"], strict=True), 1
        ):
            identity, split = r["id"], r["split"]
            offset, n = pools[split][identity]
            row = physical[identity]
            codh.check(
                all(q[k] == p[k] == r[k] for k in ("id", "group", "split", "source"))
                and all(r[k] == n[k] for k in ("id", "group", "source"))
                and timing["id"] == identity,
                "Paired identity mismatch",
            )
            jpeg = fetch_crop(identity)
            request = raw.read(q["request_member"])
            msg = json.loads(request)["messages"]
            codh.check(
                len(msg) == 2
                and msg[0]
                == {
                    "role": "system",
                    "content": system_prompt,
                }
                and msg[1]["role"] == "user"
                and msg[1]["content"] == ""
                and len(msg[1]["images"]) == 1,
                "Extra model context",
            )
            codh.check(
                codh.digest(request) == r["request_sha256"]
                and base64.b64decode(msg[1]["images"][0], validate=True)
                == jpeg
                == images[split].read(r["source"] + ".jpg")
                and codh.digest(jpeg) == r["source"],
                "Different query bytes",
            )
            http_bytes = raw.read(q["http_member"])
            codh.check(codh.digest(http_bytes) == q["http_sha256"], "Raw HTTP mismatch")
            http = json.loads(http_bytes)
            codh.check(
                http["message"]["content"].encode()
                == raw.read(q["utf8_member"])
                == q["text"].encode(),
                "Changed response",
            )
            codh.check(
                n["seconds"] == p["native_seconds"]
                and timing["http_seconds"] == q["http_seconds"] == p["http_seconds"]
                and http["load_duration"] == timing["load_duration"],
                "Clock mismatch",
            )
            clocks.append(
                dict(
                    ordinal=ordinal,
                    split=split,
                    id=identity,
                    group=r["group"],
                    source=r["source"],
                    original_native_split_ordinal=offset,
                    native_all_outputs_seconds=n["seconds"],
                    qwen_request_seconds=timing["http_seconds"],
                    qwen_load_ns=http["load_duration"],
                )
            )
            occurrences = {k: [] for k in CATEGORIES}
            for role in ROLES:
                learned = v[identity, role, "open_learned"]
                large = v[identity, role, "qwen"]
                codh.check(
                    learned["opening"] == large["opening"] == p["target"]
                    and learned["head"] == row["head"]
                    and row["xu_ids"] == [learned["xu_id"]],
                    "Detached edition",
                )
                for arm in ARMS:
                    vv = v[identity, role, arm]
                    codh.check(
                        vv["literal"] == p[arm]
                        and vv["source"] == r["source"]
                        and vv["answer"]
                        == (q["text"] if arm == "qwen" else n["arms"][arm]["gloss"]),
                        "Review identity mismatch",
                    )
                if large["stopped_whole"] and not large["literal"]:
                    occurrences[CATEGORIES[0]].append(role)
                if learned["stopped_whole"] and not large["stopped_whole"]:
                    occurrences[CATEGORIES[1]].append(role)
                if large["stopped_whole"] and not learned["stopped_whole"]:
                    occurrences[CATEGORIES[2]].append(role)
            occurrences[CATEGORIES[3]] = [
                a
                for a in ARMS
                if v[identity, "primary", a]["stopped_whole"]
                != v[identity, "secondary", a]["stopped_whole"]
            ]
            selected_categories = []
            for key, yes in occurrences.items():
                if yes:
                    counts[key] += 1
                    if key not in first:
                        first[key] = ordinal
                        selected_categories.append(key)
            a = n["arms"]["open_learned"]
            head_scope[split]["head_exact"] += a["head"] == row["head"]
            head_scope[split]["clause_exact"] += p["open_learned"]
            head_scope[split]["correct_clause_other_head"] += (
                p["open_learned"] and a["head"] != row["head"]
            )
            if selected_categories:
                which = [v[identity, role, a] for role in ROLES for a in ARMS]
                witness = page_witness(row, xu[learned["xu_id"]], jpeg, upstream)
                specimens[ordinal] = dict(
                    categories=selected_categories,
                    ordinal=ordinal,
                    split=split,
                    id=identity,
                    group=r["group"],
                    witness=witness,
                    judgments=[
                        {
                            k: rv[k]
                            for k in (
                                "reviewer",
                                "arm",
                                "literal",
                                "answer",
                                "fidelity",
                                "stopped_whole",
                                "uncertain",
                            )
                        }
                        for rv in which
                    ],
                )
    timing = {}
    for name, subset in (("all", clocks), ("after_first", clocks[1:])):
        ns = sum(r["native_all_outputs_seconds"] for r in subset)
        qs = sum(r["qwen_request_seconds"] for r in subset)
        codh.check(
            ns == cost["times"][name]["native"] and qs == cost["times"][name]["http"],
            "Mismatched published times",
        )
        timing[name] = dict(
            n=len(subset),
            native_all_outputs_seconds=ns,
            qwen_http_seconds=qs,
            http_over_native=qs / ns,
            server_reported_load_seconds=sum(r["qwen_load_ns"] for r in subset) * 1e-9,
        )
    return dict(
        bindings=dict(
            meaning=MEANING_SHA,
            recount=RECOUNT_SHA,
            native=NATIVE_PIN,
            qwen=QWEN_PIN,
            paired_cost=RESULT_PIN,
            panel=RESERVE_PIN,
            xu_tar=TAR_SHA,
            xu_local=codh.XU_SHA,
            codh_zip=codh.ZIP_SHA,
            publisher_tables=codh.SOURCE_PINS,
        ),
        distinct_pictures=48,
        distinct_families=len(groups),
        categories={
            k: dict(n=counts[k], first_ordinal=first.get(k)) for k in CATEGORIES
        },
        specimens=list(specimens.values()),
        head_scope=dict(head_scope),
        clocks=clocks,
        clock_summary=timing,
        native_reader_restore_seconds=native["reader_load_seconds"],
        qwen_server_lifetime_seconds=stats["resources"]["server_seconds"],
        code_sha256=codh.file_hash(Path(__file__)),
        scope="One reference-assisted model reader compared the two selected printed columns to their separately archived transcription. Original query clocks are the single-thread complete optical reader and serialized GPU HTTP requests. These clocks have distinct boundaries.",
    )


if __name__ == "__main__":
    result = run()
    path = OUT / "result.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(codh.file_hash(path), result["categories"], result["head_scope"])
