"""Score frozen Egyptian reader outputs against addressed premium edition readings."""

import argparse
import base64
from collections import Counter, defaultdict
from io import BytesIO
import gzip
import json
from zipfile import ZipFile, ZipInfo
from pathlib import Path

import numpy as np

from ilm.tla_contextual_reader import Reader
from scripts.etym import tla_open_form_data as data
from scripts.reserve_tla_open_forms import (
    ARMS,
    OUT,
    PROTOCOL,
    PROTOCOL_SHA,
    ROOT,
    SPLITS,
    check,
    fit,
    native,
)

RESERVATION = "c3cc75436cd1a465150d302e292885260d7414fd1c373df291683a3549977a0d"
FIELDS = ("lemma_id", "transliteration", "upos", "grammatical_gloss")
CONTROLS = ("nearest", "bag", "context_only", "frequency", "original")


def training():
    labels, analysis = Counter(), set()
    for row in fit.records(fit.checked("fit.jsonl.gz")):
        for label in row["labels"]:
            labels[label["lemma_id"]] += 1
            analysis.add(tuple(label[f] for f in FIELDS))
    return labels, analysis


def verified_release(seal, dictionary):
    """Authenticate both complete source/output populations before either reference join."""
    check(
        native.file_hash(PROTOCOL) == PROTOCOL_SHA
        and native.file_hash(data.RESERVATION) == RESERVATION,
        "Assessment registration or reservation mismatch",
    )
    data.authenticate(data.FREEZE, seal)
    enrolled = json.loads(data.RESERVATION.read_bytes())
    old = Reader.load(ROOT / "models/tla_contextual_reader")
    images = set()
    known = 0
    with ZipFile(data.FREEZE.parent / "pixels.zip") as archive:
        check(
            len(archive.namelist()) == len(set(archive.namelist())),
            "Duplicate archive member",
        )
        for split in SPLITS:
            name = split + ".sources.jsonl.gz"
            check(
                native.file_hash(OUT / name) == enrolled["files"][name],
                "Independent roster changed",
            )
            released = native.records(
                data.FREEZE.parent / (split + ".emissions.jsonl.gz")
            )
            for row, case in zip(native.records(OUT / name), released, strict=True):
                check(
                    all(case[k] == row[k] for k in ("id", "component", "source")),
                    "Wrong source",
                )
                line = archive.read(row["source"] + ".png")
                check(native.H(line) == row["source"], "Source SHA")
                keys = native.read(line)
                images.add(row["source"])
                real = old.predict(line, mode="context")["words"]
                for span, word, previous in zip(
                    row["words"], case["words"], real, strict=True
                ):
                    check(
                        all(word[k] == v for k, v in span.items()),
                        "Word address mismatch",
                    )
                    key = word["focal_png"]
                    raw = archive.read(key + ".png")
                    check(
                        native.H(raw) == key
                        and native.read(raw) == (keys[word["word"]],),
                        "Focal image",
                    )
                    images.add(key)
                    predictions = word["arms"]
                    check(
                        set(predictions) == set(ARMS)
                        and predictions["original"] == previous,
                        "Original reader differs",
                    )
                    check(
                        (previous["status"] == "unknown_form") == word["oov"],
                        "OOV membership",
                    )
                    if not word["oov"]:
                        check(
                            all(r == previous for r in predictions.values()),
                            "Known reading changed",
                        )
                        known += 1
                    for record in predictions.values():
                        check(
                            record["dictionary"]
                            == dictionary.get(record["predicted"]["lemma_id"]),
                            "Unattributed dictionary return",
                        )
                        for f in FIELDS:
                            ranked = record["marginals"][f]
                            check(
                                record["predicted"][f]
                                == (ranked[0][0] if ranked else None),
                                "Reported marginal winner differs",
                            )
                        c = record["candidates"]
                        check(
                            record["joint_map"] == (c[0]["analysis"] if c else None),
                            "Reported MAP differs",
                        )
        check(
            set(archive.namelist()) == {s + ".png" for s in images},
            "Unaccounted frozen image",
        )
    return dict(
        original_reader_positions=sum(v["words"] for v in enrolled["counts"].values()),
        invariant_known_positions=known,
        unique_images=len(images),
    )


def strict(entry):
    return entry.get("wording") if entry and entry["status"] == "german" else None


def summarize_arm(record, gold, dictionary):
    pred = record["predicted"]
    gold_words = strict(dictionary.get(gold["lemma_id"]))
    written = strict(record["dictionary"])
    hits = {f: gold[f] is not None and pred[f] == gold[f] for f in FIELDS}
    hits["joint_map"] = all(gold[f] is not None for f in FIELDS) and record[
        "joint_map"
    ] == [gold[f] for f in FIELDS]
    return dict(
        predicted=pred,
        joint_map=record["joint_map"],
        status=record["status"],
        hits=hits,
        dictionary_status=(record["dictionary"] or {}).get("status"),
        wording=written,
        wording_correct=bool(written and gold_words and written == gold_words),
        correct_id_with_wording=bool(hits["lemma_id"] and written),
    )


def stratum(row):
    if row["gold"]["lemma_id"] is None:
        return "unavailable"
    count = row["fit_lemma_count"]
    return (
        "unseen_id"
        if not count
        else ("rare_1_to_4" if count < 5 else "frequent_5_plus")
    )


def matched(rows, control, draws):
    pairs = [
        (
            r["arms"]["backoff"]["hits"]["lemma_id"],
            r["arms"][control]["hits"]["lemma_id"],
        )
        for r in rows
    ]
    grouped = defaultdict(list)
    for row, (b, c) in zip(rows, pairs, strict=True):
        grouped[row["component"]].append(int(b) - int(c))
    means = np.array([np.mean(grouped[k]) for k in sorted(grouped)])
    estimate = float(means.mean()) if len(means) else None
    ci = (
        np.percentile(means[draws].mean(axis=1), [2.5, 97.5]).tolist()
        if len(means)
        else None
    )
    return dict(
        words=len(rows),
        components=len(means),
        both=sum(a and b for a, b in pairs),
        gains=sum(a and not b for a, b in pairs),
        losses=sum(b and not a for a, b in pairs),
        neither=sum(not a and not b for a, b in pairs),
        component_mean=estimate,
        interval95=ci,
    )


def count_arm(rows, arm):
    records = [r["arms"][arm] for r in rows]
    return dict(
        words=len(rows),
        answered=sum(r["predicted"]["lemma_id"] is not None for r in records),
        **{f: sum(r["hits"][f] for r in records) for f in (*FIELDS, "joint_map")},
        dictionary_returns=sum(bool(r["wording"]) for r in records),
        exact_stored_wording=sum(r["wording_correct"] for r in records),
        correct_id_with_wording=sum(r["correct_id_with_wording"] for r in records),
    )


def aggregate(rows, split):
    novel = [r for r in rows if r["oov"]]
    n = len({r["component"] for r in novel})
    rng = np.random.default_rng(74031 if split == "dev" else 74032)
    draws = rng.integers(n, size=(10000, n)) if n else []
    comparisons = {c: matched(novel, c, draws) for c in CONTROLS}
    sets = {
        "all": rows,
        "known": [r for r in rows if not r["oov"]],
        "unseen": novel,
        "seen_id": [r for r in novel if r["fit_lemma_count"] > 0],
        "all_signs_in_fit": [r for r in novel if not r["unseen_sign_cells"]],
        "has_unseen_sign": [r for r in novel if r["unseen_sign_cells"]],
    }
    for group in ("unavailable", "unseen_id", "rare_1_to_4", "frequent_5_plus"):
        sets[group] = [r for r in novel if stratum(r) == group]
    counts = {s: {a: count_arm(rs, a) for a in ARMS} for s, rs in sets.items()}
    lines = defaultdict(list)
    for row in rows:
        lines[row["line_id"]].append(row)
    full = {
        arm: {
            f: sum(
                all(r["arms"][arm]["hits"][f] for r in line) for line in lines.values()
            )
            for f in ("lemma_id", "joint_map")
        }
        for arm in ARMS
    }
    return dict(
        counts=counts,
        comparisons=comparisons,
        lines=len(lines),
        whole_lines=full,
        lines_with_annotation_failure=sum(
            any(r["gold"]["lemma_id"] is None for r in line) for line in lines.values()
        ),
        oov_with_fitted_tuple=sum(r["gold_tuple_in_fit"] for r in novel),
        passed=all(
            comparisons[c]["interval95"] and comparisons[c]["interval95"][0] > 0
            for c in ("nearest", "bag")
        ),
    )


def authenticate_shortlist(native_seal, qwen_seal):
    directory = ROOT / "references/evidence/tla_open_form_qwen"
    check(
        native.file_hash(directory / "freeze.json") == qwen_seal,
        "Wrong external shortlist seal",
    )
    check(
        native.file_hash(OUT / "shortlist_reservation.json")
        == "7843e56f7b541ffdf79744d0c9ffb96779f339eeb706e258d6cabdf2598d062b",
        "Shortlist changed",
    )
    check(
        native.file_hash(directory / "reservation.json")
        == "6e643ad791cee2f020540bb51b552743c98542bd15243cdaa440f8b4835765cb",
        "Producer shortlist changed",
    )
    selected = json.loads((OUT / "shortlist_reservation.json").read_bytes())["cases"]
    check(
        selected == json.loads((directory / "reservation.json").read_bytes())["cases"],
        "Independently selected words differ",
    )
    seal = json.loads((directory / "freeze.json").read_bytes())
    check(
        seal["bindings"].get(str(data.FREEZE.relative_to(ROOT))) == native_seal,
        "Native binding",
    )
    for name, digest in seal["bindings"].items():
        path = (ROOT / name).resolve()
        check(
            path.is_relative_to(ROOT) and native.file_hash(path) == digest,
            "Changed binding: " + name,
        )
    required = {
        "plan.json",
        "requests.zip",
        "dev.emissions.json",
        "test.emissions.json",
        "pixels.zip",
        "raw.zip",
        "cost.json",
    }
    check(required <= seal["files"].keys(), "Missing shortlist release file")
    for name, digest in seal["files"].items():
        path = directory / name
        check(
            Path(name).name == name and native.file_hash(path) == digest,
            "Changed shortlist archive: " + name,
        )
    with ZipFile(directory / "raw.zip") as raw:
        check(raw.testzip() is None, "Corrupt shortlist HTTP/UTF8 archive")
    with ZipFile(directory / "pixels.zip") as pictures:
        for name in pictures.namelist():
            check(
                name == native.H(pictures.read(name)) + ".png",
                "Changed shortlist picture",
            )
    dictionary = data.dictionary()
    for split in SPLITS:
        responses = json.loads((directory / (split + ".emissions.json")).read_bytes())[
            "cases"
        ]
        chosen = {w["id"] for w in selected[split]}
        ranked = {}
        for case in native.records(
            data.FREEZE.parent / (split + ".emissions.jsonl.gz")
        ):
            for w in case["words"]:
                if w["id"] in chosen:
                    ranked[w["id"]] = [
                        v[0] for v in w["arms"]["backoff"]["marginals"]["lemma_id"][:8]
                    ]
        with ZipFile(directory / "raw.zip") as raw, ZipFile(
            directory / "pixels.zip"
        ) as pictures:
            for item, expected in zip(responses, selected[split], strict=True):
                check(
                    all(item[k] == v for k, v in expected.items()),
                    "Wrong shortlist word",
                )
                word_id = item["id"]
                order = sorted(
                    ranked[word_id],
                    key=lambda lid: (
                        native.H(
                            native.dump(
                                ["tla-open-form-qwen-letter-v1", split, word_id, lid]
                            )
                        ),
                        lid,
                    ),
                )
                check(
                    item["native_top1"] == ranked[word_id][0] and len(set(order)) == 8,
                    "Native top eight",
                )
                choices = item["choices"]
                for lid, letter, option in zip(order, "ABCDEFGH", choices, strict=True):
                    check(
                        (lid, letter, dictionary.get(lid))
                        == (option["lemma_id"], option["letter"], option["record"]),
                        "Wrong candidate",
                    )
                req = raw.read(item["request_member"])
                check(native.H(req) == item["request_sha256"], "Wrong request bytes")
                user = json.loads(req)["messages"][-1]
                check(
                    [
                        native.H(base64.b64decode(img, validate=True))
                        for img in user["images"]
                    ]
                    == [item["source"], item["focal_png"]],
                    "Wrong input pixels",
                )
                check(
                    raw.read(item["utf8_member"]).decode() == item["text"]
                    and native.H(pictures.read(item["png"] + ".png")) == item["png"],
                    "Response mismatch",
                )
                vote = item["text"].strip()
                letter = (
                    vote if item["stop"] == "eos" and vote in list("ABCDEFGH") else None
                )
                predicted = order[ord(letter) - ord("A")] if letter else None
                check(
                    (letter, predicted) == (item["letter"], item["predicted_lemma_id"]),
                    "Letter readback",
                )


def evaluate(seal, qwen_seal):
    authenticate_shortlist(seal, qwen_seal)
    dictionary = data.dictionary()
    verification = verified_release(seal, dictionary)
    freq, fitted_tuples = training()
    rows, specimens, aligned = [], {}, []
    for split in SPLITS:
        chosen = {}
        cases = native.records(data.FREEZE.parent / (split + ".emissions.jsonl.gz"))
        references = data.references(split, freeze_path=data.FREEZE, freeze_sha256=seal)
        for case, ref in zip(cases, references, strict=True):
            check(
                (case["id"], case["component"]) == (ref["id"], ref["component"]),
                "Reference address",
            )
            aligned.append(
                dict(split=split, **{k: v for k, v in ref.items() if k != "labels"})
            )
            for word, gold in zip(case["words"], ref["labels"], strict=True):
                check(
                    all(word[k] == gold[k] for k in ("id", "word", "position")),
                    "Gold word alignment",
                )
                row = {k: v for k, v in word.items() if k != "arms"}
                row.update(
                    split=split,
                    line_id=case["id"],
                    component=case["component"],
                    source=case["source"],
                    gold=gold,
                    fit_lemma_count=freq[gold["lemma_id"]],
                    gold_tuple_in_fit=tuple(gold[f] for f in FIELDS) in fitted_tuples,
                    gold_dictionary_status=(dictionary.get(gold["lemma_id"]) or {}).get(
                        "status"
                    ),
                    gold_wording=strict(dictionary.get(gold["lemma_id"])),
                    arms={
                        arm: summarize_arm(rec, gold, dictionary)
                        for arm, rec in word["arms"].items()
                    },
                )
                rows.append(row)
                if not word["oov"]:
                    continue
                correct = row["arms"]["backoff"]["hits"]["lemma_id"]
                roles = ["correct" if correct else "incorrect"]
                for c in ("nearest", "bag"):
                    if row["arms"][c]["hits"]["lemma_id"] != correct:
                        roles.append(c + ("_gain" if correct else "_loss"))
                for role in roles:
                    if role not in chosen:
                        chosen[role] = dict(
                            word_id=row["id"],
                            line_id=row["line_id"],
                            source=row["source"],
                            focal_png=row["focal_png"],
                            gold=gold,
                            arms=word["arms"],
                        )
        specimens[split] = {
            k: chosen.get(k)
            for k in (
                "correct",
                "incorrect",
                "nearest_gain",
                "nearest_loss",
                "bag_gain",
                "bag_loss",
            )
        }
    results = {s: aggregate([r for r in rows if r["split"] == s], s) for s in SPLITS}
    for name, values in (("scores", rows), ("alignments", aligned)):
        save(
            name + ".jsonl.gz",
            gzip.compress(b"".join(native.dump(r) + b"\n" for r in values), mtime=0),
        )
    save("specimens.json", native.dump(specimens) + b"\n")
    keys = sorted(
        {
            v[k]
            for cases in specimens.values()
            for v in cases.values()
            if v
            for k in ("source", "focal_png")
        }
    )
    archive = BytesIO()
    with ZipFile(data.FREEZE.parent / "pixels.zip") as frozen, ZipFile(
        archive, "w"
    ) as out:
        for key in keys:
            name = key + ".png"
            out.writestr(ZipInfo(name), frozen.read(name))
    save("specimens.zip", archive.getvalue())
    summary = dict(
        freeze_sha256=seal,
        shortlist_freeze_sha256=qwen_seal,
        reservation_sha256=RESERVATION,
        protocol_sha256=PROTOCOL_SHA,
        scorer_sha256=native.file_hash(__file__),
        verification=verification,
        splits=results,
        passed=all(r["passed"] for r in results.values()),
        files={
            n: native.file_hash(OUT / n)
            for n in (
                "scores.jsonl.gz",
                "alignments.jsonl.gz",
                "specimens.json",
                "specimens.zip",
            )
        },
    )
    save("result.json", native.dump(summary) + b"\n")
    return native.file_hash(OUT / "result.json")


def save(name, payload):
    p = OUT / name
    if p.exists():
        check(p.read_bytes() == payload, "Existing assessment differs: " + name)
    else:
        p.write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--shortlist-freeze-sha256", required=True)
    args = parser.parse_args()
    print(evaluate(args.freeze_sha256, args.shortlist_freeze_sha256))
