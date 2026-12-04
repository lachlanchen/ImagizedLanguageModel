"""Authenticate free definition images and compare every reply with the recorded senses."""

import argparse
import base64
from collections import Counter
from functools import lru_cache
import gzip
import json
import re
from pathlib import Path
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import affix_definition_data as data
from scripts.measure_tla_wording import chrf2
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    OUT,
    SPLITS,
    compact,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)

ARMS = ("masked", "edit", "nearest", "base", "exchanged")
METHODS = ARMS + ("qwen",)
RESERVATION = OUT / "reservation.json"
RESERVATION_SHA = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
TRAIN_MODEL = Path("models/derivative_mask_writer")
WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", flags=re.UNICODE)


def words(text):
    return WORD.findall(text.casefold())


def zipped_rows(rows):
    return gzip.compress(b"".join(compact(row) + b"\n" for row in rows), mtime=0)


def natural(stop):
    return stop in {"eos", "copied_end", "end_of_template"}


def verified_archive(path):
    """Reject duplicate member names and validate even unreferenced pixel members."""
    images = {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            blob = archive.read(member)
            digest = sha(blob)
            require(
                member.filename == digest + ".png" and digest not in images,
                f"Invalid pixel member in {path}",
            )
            images[digest] = blob
    return images


def verify_commitments(value, terms, generated, lookup):
    """Read the emitted words and terminal event back from all four sealed passes."""
    trace = value["trace"]
    extra = list(dict.fromkeys(t for t in terms[:96] if t not in lookup))
    require(extra == trace["inserted_source_surfaces"], "Wrong optical-copy vocabulary")
    count = trace["count"]
    slots = [None] * count
    require(1 <= count <= 48 and len(trace["stages"]) == 4, "Invalid word canvas")
    for step, stage in enumerate(trace["stages"], 1):
        for slot, address, prob in zip(
            stage["committed"], stage["addresses"], stage["p"], strict=True
        ):
            require(
                0 <= slot < count and slots[slot] is None and 0 <= prob <= 1,
                "Duplicate or invalid commitment",
            )
            require(
                0 <= address <= len(generated) + len(extra), "Invalid surface address"
            )
            slots[slot] = address
        require(
            sum(x is not None for x in slots) == (count * step + 3) // 4,
            "Wrong pass coverage",
        )
    end = slots.index(0) if 0 in slots else count
    text = " ".join(
        generated[x - 1] if x <= len(generated) else extra[x - len(generated) - 1]
        for x in slots[:end]
    )
    require(
        text == value["text"] and value["stop"] == ("eos" if end < count else "no_eos"),
        "Wrong weighted-surface output or termination",
    )


def authenticate(native_pin, qwen_pin, fit):
    require(file_sha(RESERVATION) == RESERVATION_SHA, "Panel changed")
    data.authenticate(native_pin, qwen_pin)
    reservation = read(RESERVATION)
    panel_ids = {r["id"] for split in SPLITS for r in reservation["cases"][split]}
    train_by_id = {r["id"]: r for r in fit}
    with gzip.open(TRAIN_MODEL / "words.json.gz", "rt") as handle:
        vocabulary = json.load(handle)
    generated = vocabulary["lexical"][: vocabulary["output_count"]]
    lookup = set(generated)
    fit_texts = {t for r in fit for t in r["definitions"]}
    native, originals = {}, {}
    for split in SPLITS:
        sources = list(data.inputs(split))
        reserve = read_rows(OUT / (split + ".sources.jsonl.gz"))
        cases = read_rows(data.NATIVE / (split + ".emissions.jsonl.gz"))
        images = verified_archive(data.NATIVE / (split + ".pixels.zip"))
        by_id = {r["id"]: r for r in cases}
        for source, row, addr in zip(sources, cases, reserve, strict=True):
            sid = row["id"]
            require(
                all(row[k] == addr[k] for k in ("id", "source", "group", "donor_id")),
                "Source/donor address changed",
            )
            page = images[row["source"]]
            require(
                page == source_bytes(source)
                and ink.read_source(page) == {k: source[k] for k in FIELDS},
                "Source field readback failed",
            )
            arms = row["arms"]
            verify_commitments(
                arms["masked"],
                " ".join(source[k] for k in FIELDS).split(),
                generated,
                lookup,
            )
            for name in ("edit", "nearest", "base"):
                value = arms[name]
                require(
                    value["stop"] == ("eos" if value["text"] else "empty"),
                    "Wrong intact closure",
                )
            require(set(arms) == set(ARMS), "Condition missing")
            donor = by_id[row["donor_id"]]["arms"]["masked"]
            require(all(arms["exchanged"][k] == donor[k] for k in donor), "Wrong donor")
            require(
                arms["base"]["text"] == source["base_gloss"], "Wrong base definition"
            )
            nearest = arms["nearest"]
            require(
                nearest["text"]
                == train_by_id[nearest["training_id"]]["definitions"][0],
                "Detached intact FIT answer",
            )
            for arm, value in arms.items():
                text = value["text"]
                require(value["length"] == len(text.split()), "Wrong native word count")
                require(
                    value["verbatim_train"] == (text in fit_texts),
                    "Wrong training membership",
                )
                png = images[value["png"]]
                require(
                    ink.read_answer(png) == text and ink.answer(text) == png,
                    f"Answer readback failed on {sid}/{arm}",
                )
                if sid in panel_ids:
                    originals[value["png"]] = png
            if sid in panel_ids:
                originals[row["source"]] = page
        native[split] = cases
    images = verified_archive(data.QWEN / "pixels.zip")
    qrows = read(data.QWEN / "responses.json")["cases"]
    expected = [r for split in SPLITS for r in reservation["cases"][split]]
    request_plan = data.QWEN / "requests.json"
    require(
        file_sha(request_plan)
        == "ef4362b4c6e9c9cac3c4594199bc06d5dc32bba4df986f160dd3c26f5c3ace57",
        "Pre-fit Qwen requests changed",
    )
    prefit = read(request_plan)["cases"]
    with ZipFile(data.QWEN / "raw.zip") as raw, ZipFile(
        data.QWEN / "requests.zip"
    ) as requests:
        for case, src, planned in zip(qrows, expected, prefit, strict=True):
            require(
                all(case[k] == src[k] for k in ("id", "group", "source", "split")),
                "Wrong Qwen address",
            )
            require(
                images[src["source"]] == originals[src["source"]], "Qwen source differs"
            )
            txt = raw.read(case["utf8_member"]).decode()
            require(txt == case["text"], "Wrong Qwen UTF-8")
            resp = raw.read(case["http_member"])
            require(sha(resp) == case["http_sha256"], "Unbound HTTP body")
            if case["stop"] != "failed":
                require(
                    json.loads(resp)["message"]["content"] == txt, "Wrong returned text"
                )
            body = requests.read(planned["request_member"])
            require(
                planned["id"] == case["id"] and sha(body) == planned["request_sha256"],
                "Wrong pre-fit request",
            )
            if "request_member" in case and case["request_member"] in raw.namelist():
                require(
                    raw.read(case["request_member"]) == body,
                    "Submitted request differs",
                )
            if "request_sha256" in case:
                require(
                    case["request_sha256"] == sha(body),
                    "Submitted request digest differs",
                )
            req = json.loads(body)
            given = [
                base64.b64decode(i, validate=True)
                for m in req["messages"]
                for i in m.get("images", [])
            ]
            require(
                given == [originals[src["source"]]], "Qwen received different image"
            )
            png = images[case["png"]]
            try:
                normalized = ink.normalized(txt)
            except ValueError:
                from scripts.compare_qwen_pictured_translation import render

                require(png == render(txt), "Wrong Unicode rendering")
            else:
                require(png == ink.answer(normalized), "Wrong ASCII rendering")
            originals[case["png"]] = png
    return native, {r["id"]: r for r in qrows}, originals


def fit_inventory(fit):
    all_surfaces = {d for r in fit for d in r["definitions"]}
    receipt = read(TRAIN_MODEL / "fit.json")
    model_words = TRAIN_MODEL / "words.json.gz"
    require(
        file_sha(model_words) == receipt["files"][model_words.name],
        "Model word bank changed",
    )
    trained = set()
    eligible = set()
    for r in fit:
        senses = [t for t in r["definitions"] if 0 < len(t.split()) < 48]
        trained.update(senses[: len(receipt["sweeps"])])
        eligible.update(senses)
    with gzip.open(model_words, "rt") as f:
        vocab = json.load(f)
    generator = set(vocab["lexical"][: vocab["output_count"]])
    require(
        generator == {w for t in eligible for w in t.split()},
        "Wrong generator inventory",
    )
    return all_surfaces, trained, {w for t in trained for w in words(t)}, generator


@lru_cache(maxsize=25000)
def target_png(text):
    return sha(ink.answer(text))


def score_answer(value, ref, base, nearest, source, banks):
    text = value["text"]
    all_fit, trained, train_words, _ = banks
    unseen = [w for w in words(text) if w not in train_words]
    source_words = set(words(source))
    native_exact = value["png"] in {target_png(t) for t in ref}
    text_exact = text in ref
    return dict(
        png=value["png"],
        text=text,
        stop=value["stop"],
        reported_length=value["length"],
        characters=len(text),
        whitespace_words=len(text.split()),
        exact=text_exact,
        native_exact=native_exact,
        stopped_exact=bool(text and natural(value["stop"]) and text_exact),
        chrf2=max(chrf2("".join(text.split()), "".join(t.split())) for t in ref),
        matches_base=text == base,
        matches_nearest=text == nearest,
        matches_fit=text in all_fit,
        matches_optimized=text in trained,
        new_composition=bool(
            text and text != base and text != nearest and text not in all_fit
        ),
        unseen_words_in_source=[w for w in unseen if w in source_words],
        unseen_words_elsewhere=[w for w in unseen if w not in source_words],
    )


def summarize(rows, arm):
    values = [r["arms"][arm] for r in rows if arm in r["arms"]]
    flags = (
        "exact",
        "native_exact",
        "stopped_exact",
        "matches_base",
        "matches_nearest",
        "matches_fit",
        "matches_optimized",
        "new_composition",
    )
    counts = {f: sum(v[f] for v in values) for f in flags}
    counts.update(
        n=len(values),
        stops=Counter(v["stop"] for v in values),
        mean_chrf2=sum(v["chrf2"] for v in values) / len(values),
        empty=sum(not v["text"] for v in values),
        new_composition_stopped_exact=sum(
            v["stopped_exact"] and v["new_composition"] for v in values
        ),
    )
    for f in ("unseen_words_in_source", "unseen_words_elsewhere"):
        occurrences = [w for v in values for w in v[f]]
        counts[f] = dict(
            cases=sum(bool(v[f]) for v in values),
            types=len(set(occurrences)),
            tokens=len(occurrences),
        )
    return counts


def evaluate(native_pin, qwen_pin):
    fit = list(data.train())
    cases, qwen, originals = authenticate(native_pin, qwen_pin, fit)
    banks = fit_inventory(fit)
    result = dict(
        native=native_pin,
        qwen=qwen_pin,
        reservation=RESERVATION_SHA,
        fit_surface_counts=dict(
            all=len(banks[0]),
            optimized=len(banks[1]),
            lexical_types=len(banks[2]),
            generator_words=len(banks[3]),
        ),
        splits={},
        credit="WordNet 3.0, Princeton University; see original licence in affix_definition_data/WORDNET-LICENSE.txt.",
    )
    all_rows = []
    for split in SPLITS:
        joined = []
        # This first authorized reference read follows both complete archive checks.
        for ordinal, (row, ref) in enumerate(
            zip(cases[split], data.references(split, native_pin, qwen_pin), strict=True)
        ):
            sid = row["id"]
            require(
                ref["id"] == sid and ref["source"] == row["source"], "Wrong reference"
            )
            page = " ".join(ref[k] for k in FIELDS)
            outputs = dict(row["arms"])
            if sid in qwen:
                outputs["qwen"] = qwen[sid]
            scored = {
                a: score_answer(
                    v,
                    ref["definitions"],
                    ref["base_gloss"],
                    outputs["nearest"]["text"],
                    page,
                    banks,
                )
                for a, v in outputs.items()
            }
            emitted = scored["masked"]["text"].split()
            source_slots = set(page.split()[:96])
            require(
                set(emitted) <= banks[3] | source_slots, "Word outside optical motor"
            )
            scored["masked"]["source_only_motor_words"] = [
                w for w in emitted if w not in banks[3]
            ]
            joined.append(
                dict(
                    id=sid,
                    group=row["group"],
                    split=split,
                    ordinal=ordinal,
                    source=row["source"],
                    donor_id=row["donor_id"],
                    fields={k: ref[k] for k in FIELDS},
                    references=ref["definitions"],
                    addresses=ref["addresses"],
                    arms=scored,
                )
            )
        result["splits"][split] = dict(
            cases=len(joined),
            groups=len({r["group"] for r in joined}),
            sense_counts=Counter(len(r["references"]) for r in joined),
            arms={a: summarize(joined, a) for a in METHODS},
            panel={
                a: summarize([r for r in joined if "qwen" in r["arms"]], a)
                for a in METHODS
            },
        )
        all_rows.extend(joined)
    ledger = OUT / "scores.jsonl.gz"
    save(ledger, zipped_rows(all_rows))
    result["ledger_sha256"] = file_sha(ledger)
    save(OUT / "numeric.json", encode(result))
    return [r for r in all_rows if "qwen" in r["arms"]], originals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_sha256")
    parser.add_argument("qwen_sha256")
    args = parser.parse_args()
    evaluate(args.native_sha256, args.qwen_sha256)
