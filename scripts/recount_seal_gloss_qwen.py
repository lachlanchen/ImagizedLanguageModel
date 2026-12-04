"""Check the matched literal panel against raw response bytes and original Xu records."""

import base64
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

from scripts.etym import shuowen_codh_source as edition
from scripts.etym import shuowen_seal_gloss_data as data

ROOT = edition.ROOT
EVIDENCE = ROOT / "references/evidence"
NATIVE = EVIDENCE / "shuowen_seal_gloss"
QWEN = EVIDENCE / "seal_gloss_qwen"
OUT = EVIDENCE / "seal_gloss_qwen_recount"
EXTERNAL = EVIDENCE / "seal_gloss_cost/result.json"
RESULT_PIN = "d17e1530123a01ac671f72db107b3a78e7b290da228e8765058fcbd8f66119e2"
NATIVE_PIN = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
QWEN_PIN = "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f"
RESERVE_PIN = "a452c33368392d8b4a04c3666acec38e975696642b12d064642e1b113ab81a0e"
ARMS = ("open_learned", "open_optical", "open_pixel", "closed_learned")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def opening(text):
    first, stop, _ = text.partition("。")
    if not stop or not first.endswith("也") or not 2 <= len(first) <= 5:
        return None
    if all(
        ord(c) == 0x3007
        or 0x3400 <= ord(c) <= 0x4DBF
        or 0x4E00 <= ord(c) <= 0x9FFF
        or 0x20000 <= ord(c) <= 0x323AF
        for c in first[:-1]
    ):
        return first
    return None


def one(row, reply, frozen, ref, source, xu, attested, wire, pixels, crop):
    identity = row["id"]
    check(
        all(reply[k] == row[k] for k in ("id", "source", "group", "split"))
        and all(frozen[k] == row[k] for k in ("id", "source", "group"))
        and ref["id"] == source["id"] == identity,
        "Source identity mismatch",
    )
    check(
        source["xu_ids"] == [ref["xu_id"]]
        and source["head"] == ref["head"] == xu[ref["xu_id"]]["char"],
        "Edition identity mismatch",
    )
    original = xu[ref["xu_id"]]["text"]
    gold = opening(original)
    check(
        gold and ref["text"] == original and gold == ref["gloss"],
        "Reference differs from original Xu text",
    )

    jpeg = crop(identity)
    req = wire.read(reply["request_member"])
    check(sha256(req).hexdigest() == row["request_sha256"], "Changed request")
    user = json.loads(req)["messages"][1]
    check(
        len(user["images"]) == 1
        and base64.b64decode(user["images"][0], validate=True) == jpeg
        and user["content"] == ""
        and pixels.read(row["source"] + ".jpg") == jpeg
        and sha256(jpeg).hexdigest() == row["source"],
        "Unmatched source image",
    )
    utf = wire.read(reply["utf8_member"])
    http = wire.read(reply["http_member"])
    check(
        sha256(utf).hexdigest() == reply["utf8_sha256"]
        and sha256(http).hexdigest() == reply["http_sha256"],
        "Wrong raw answer",
    )
    message = json.loads(http)
    answer = utf.decode("utf8")
    check(
        message["message"]["content"] == answer == reply["text"],
        "Raw HTTP/UTF-8 mismatch",
    )
    stopped = message.get("done") is True and message.get("done_reason") == "stop"
    check(stopped == (reply["stop"] == "eos"), "Stop differs")
    surface = answer.strip().removesuffix("。")
    literal = stopped and surface == gold
    native = {}
    for name in ARMS:
        arm = frozen["arms"][name]
        if arm["xu_id"] is not None:
            record = xu[arm["xu_id"]]
            check(
                arm["text"] == record["text"]
                and arm["head"] == record["char"]
                and arm["gloss"] == opening(record["text"]),
                "Returned native quotation differs from its Xu record",
            )
        native[name] = dict(
            gloss=arm["gloss"], xu_id=arm["xu_id"], match=arm["gloss"] == gold
        )
    other = [e for e in attested.get(surface, ()) if e["id"] != ref["xu_id"]]
    return dict(
        id=identity,
        split=row["split"],
        group=row["group"],
        jpeg_sha256=row["source"],
        xu_id=ref["xu_id"],
        head=ref["head"],
        target=gold,
        text=answer,
        raw_utf8_sha256=reply["utf8_sha256"],
        eos=stopped,
        byte_exact=stopped and utf == gold.encode(),
        qwen=literal,
        clause_shape=opening(surface + "。") == surface,
        other_entries_with_same_opening=len(other),
        first_other_entry={"id": other[0]["id"], "head": other[0]["char"]}
        if other
        else None,
        native=native,
    )


def main():
    reserve = QWEN / "reservation.json"
    check(edition.file_hash(reserve) == RESERVE_PIN, "Panel changed")
    plan = json.loads(reserve.read_bytes())["cases"]
    # The official access guard authenticates both complete releases and the original
    # source order in both splits before yielding a reference.
    refs = {
        split: {
            r["id"]: r
            for r in data.references(
                split,
                freeze_path=NATIVE / "freeze.json",
                freeze_sha256=NATIVE_PIN,
                supplemental_path=QWEN / "freeze.json",
                supplemental_sha256=QWEN_PIN,
            )
        }
        for split in ("dev", "test")
    }
    replies = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    check(
        len(plan)
        == len(replies)
        == len({r["id"] for r in plan})
        == len({r["group"] for r in plan})
        == 48,
        "Panel completeness",
    )
    source = {r["id"]: r for r in edition.sources()}
    xu = {r["id"]: r for r in edition.xu_entries()}
    attested = defaultdict(list)
    for r in xu.values():
        start = opening(r["text"])
        if start:
            attested[start].append(r)
    cases = []
    with ZipFile(QWEN / "raw.zip") as wire, edition.crop_archive() as crop:
        for split in refs:
            path = NATIVE / (split + ".emissions.jsonl.gz")
            with gzip.open(path, "rb") as stream:
                frozen = {r["id"]: r for r in map(json.loads, stream)}
            with ZipFile(NATIVE / (split + ".pixels.zip")) as pixels:
                for row, reply in zip(plan, replies, strict=True):
                    if row["split"] != split:
                        continue
                    i = row["id"]
                    cases.append(
                        one(
                            row,
                            reply,
                            frozen[i],
                            refs[split][i],
                            source[i],
                            xu,
                            attested,
                            wire,
                            pixels,
                            crop,
                        )
                    )
    check(edition.file_hash(EXTERNAL) == RESULT_PIN, "External result changed")
    external = json.loads(EXTERNAL.read_bytes())
    pair_path = EXTERNAL.with_name("pairs.jsonl.gz")
    check(
        edition.file_hash(pair_path) == external["pairs_sha256"], "Changed pair ledger"
    )
    with gzip.open(pair_path, "rb") as stream:
        for case, previous in zip(cases, map(json.loads, stream), strict=True):
            fields = ("id", "split", "group", "target", "text", "qwen")
            check(
                all(case[k] == previous[k] for k in fields)
                and case["jpeg_sha256"] == previous["source"]
                and case["eos"] == (previous["stop"] == "eos")
                and all(case["native"][arm]["match"] == previous[arm] for arm in ARMS),
                f"Paired row differs for {case['id']}",
            )
    reported = external["cohorts"]
    counts = {}
    for split in refs:
        group = [r for r in cases if r["split"] == split]
        summary = {
            k: sum(r[k] for r in group)
            for k in ("eos", "byte_exact", "qwen", "clause_shape")
        }
        summary.update(
            n=len(group),
            wrong_opening_attested_elsewhere=sum(
                not r["qwen"] and r["other_entries_with_same_opening"] > 0
                for r in group
            ),
        )
        check(
            summary["n"] == reported[split]["n"] == 24
            and summary["qwen"] == reported[split]["qwen"],
            "Qwen count differs",
        )
        for arm in ARMS:
            pairs = Counter((r["native"][arm]["match"], r["qwen"]) for r in group)
            observed = dict(
                native_only=pairs[True, False],
                both=pairs[True, True],
                qwen_only=pairs[False, True],
                neither=pairs[False, False],
            )
            check(
                all(
                    reported[split]["comparisons"][arm][k] == v
                    for k, v in observed.items()
                ),
                "Paired count differs",
            )
            summary[arm] = observed
        counts[split] = summary
    OUT.mkdir(exist_ok=True)
    raw = b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for r in cases
    )
    (OUT / "cases.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    receipt = dict(
        native_sha256=NATIVE_PIN,
        qwen_sha256=QWEN_PIN,
        reservation_sha256=RESERVE_PIN,
        original_xu_sha256=edition.XU_SHA,
        matched_result_sha256=RESULT_PIN,
        matched_pairs_sha256=external["pairs_sha256"],
        matched_rows=len(cases),
        cases_sha256=edition.file_hash(OUT / "cases.jsonl.gz"),
        cohorts=counts,
    )
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
