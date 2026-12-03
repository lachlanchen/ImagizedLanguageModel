"""Independent DEV-only checks for the Kaikki pictured-usage writer."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from urllib.parse import quote
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "references/evidence/visual_usage_writer"
OUT = ROOT / "references/evidence/visual_usage_assessment"
CHOICES = ("calibrated", "conditional", "head_only", "first", "lexical")
FREE = ("conditioned", "head_only")
DIGEST = re.compile("[0-9a-f]{64}")
SPACE = sha256(bytes(1024)).hexdigest()
PREPARATION_SHA = "a11b077d573da40ebf6fd09eabcf87b5a4466a64c59fe074902b0233bd5d06b0"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def hashfile(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def save(path, blob):
    if path.exists():
        require(path.read_bytes() == blob, f"Refusing different replay at {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(blob)


def read_pixels(path):
    """Decode ink independently, retaining the distinction between blank EOS and space."""
    surfaces = {}
    with ZipFile(path) as z:
        for member in z.infolist():
            blob = z.read(member)
            ident = sha256(blob).hexdigest()
            require(
                member.filename == ident + ".png" and ident not in surfaces,
                "Invalid/duplicate PNG digest",
            )
            with Image.open(io.BytesIO(blob)) as im:
                require(
                    im.format == "PNG" and im.mode == "L" and im.height == 32,
                    "Expected a native grayscale strip",
                )
                if im.width == 1:
                    require(im.getextrema() == (255, 255), "Nonwhite empty reply")
                    surfaces[ident] = ()
                    continue
                require(im.width % 32 == 0, "Partial native glyph")
                ink = ImageChops.invert(im)
                surfaces[ident] = tuple(
                    sha256(ink.crop((x, 0, x + 32, 32)).tobytes()).hexdigest()
                    for x in range(0, im.width, 32)
                )
    return surfaces


def check_choices(scores, choices, candidate_pngs):
    require(set(choices) == set(CHOICES), "Choice arm inventory changed")
    for mode in (
        "conditional",
        "head_only",
        "calibrated",
        *(["lexical"] if "lexical" in scores else []),
    ):
        require(
            len(scores[mode]) == len(candidate_pngs)
            and np.isfinite(scores[mode]).all(),
            "Missing or nonfinite candidate likelihood",
        )
        require(
            choices[mode]["index"] == int(np.argmax(scores[mode])), mode + " argmax"
        )
    reconstructed = np.subtract(scores["conditional"], scores["head_only"])
    require(
        np.allclose(reconstructed, scores["calibrated"], atol=2e-6, rtol=2e-6),
        "Calibrated scores differ from the recorded conditional difference",
    )
    require(choices["first"]["index"] == 0, "First comparator differs")
    for out in choices.values():
        i = out["index"]
        require(
            isinstance(i, int)
            and not isinstance(i, bool)
            and 0 <= i < len(candidate_pngs),
            "Choice outside page",
        )


def verify_inputs(cases, sources, pixels):
    """Only this source-only join may precede opening the reference iterator."""
    require(
        cases and [c["id"] for c in cases] == [s["id"] for s in sources],
        "Empty or mismatched source roster",
    )
    require(len({c["id"] for c in cases}) == len(cases), "Duplicate head ID")
    require(
        len({tuple(s["head"]) for s in sources}) == len(cases), "Repeated head pixels"
    )
    for c, s in zip(cases, sources, strict=True):
        require(pixels[c["head"]] == tuple(s["head"]), "Head pixels differ from source")
        page = c["candidates"]
        require(len(c["examples"]) == len(s["examples"]) == 2, "Missing pair")
        require(len(page) == len(s["candidates"]) >= 2, "Candidate inventory changed")
        require(
            len({tuple(z["keys"]) for z in s["examples"]}) == 2
            and len({tuple(z["keys"]) for z in s["candidates"]}) == len(page),
            "Repeated visible example or candidate",
        )
        for name in ("examples", "candidates"):
            require(
                len({q["id"] for q in c[name]}) == len(c[name]), "Duplicate item ID"
            )
            for q, p in zip(c[name], s[name], strict=True):
                require(
                    q["id"] == p["id"] and pixels[q["png"]] == tuple(p["keys"]),
                    "Item order or decoded source pixels differ",
                )
        images = [p["png"] for p in page]
        for q in c["examples"]:
            check_choices(q["scores"], q["choices"], images)
            for out in q["choices"].values():
                require(
                    pixels[out["png"]] == pixels[images[out["index"]]],
                    "Wrong answer PNG",
                )
            require(set(q["free"]) == set(FREE), "Free arm inventory changed")
            for f in q["free"].values():
                require(
                    f["length"] == len(pixels[f["png"]])
                    and f["stop"] in ("eos", "cap")
                    and 0 <= f["length"] <= 192
                    and (f["stop"] != "cap" or f["length"] == 192),
                    "Invalid free image length or terminal status",
                )
        x, y = c["examples"]
        require(
            np.allclose(
                x["scores"]["head_only"], y["scores"]["head_only"], rtol=2e-6, atol=2e-6
            )
            and x["choices"]["head_only"]["index"]
            == y["choices"]["head_only"]["index"],
            "Head-only choice depends on example",
        )
        a, b = (v["free"]["head_only"] for v in (x, y))
        require(
            a["stop"] == b["stop"] and pixels[a["png"]] == pixels[b["png"]],
            "Head-only free answer depends on example",
        )


def discrimination(conditional, targets):
    x, y = conditional
    a, b = targets
    return float(((x[a] - y[a]) + (y[b] - x[b])) / 2)


def free_exact(answer, target, stop):
    return stop == "eos" and answer == target


def bootstrap_mean(values, draws):
    values = np.asarray(values, dtype=float)
    means = values[draws].mean(axis=1)
    return dict(
        mean=float(values.mean()), ci95=np.percentile(means, [2.5, 97.5]).tolist()
    )


def paired(learned, control, draws):
    la, ca = learned.all(axis=1), control.all(axis=1)
    return dict(
        gains=int((la & ~ca).sum()),
        losses=int((~la & ca).sum()),
        both=int((la & ca).sum()),
        neither=int((~la & ~ca).sum()),
        both_rate=bootstrap_mean(la.astype(float) - ca, draws),
        individual_rate=bootstrap_mean(
            learned.mean(axis=1) - control.mean(axis=1), draws
        ),
    )


def sampled_ids(cases):
    def order(row):
        ident = row["id"]
        return sha256(
            ("kaikki-example-sense-review-v1|" + ident).encode()
        ).digest(), ident

    return [r["id"] for r in sorted(cases, key=order)[:24]]


def lengths(seq):
    if not seq:
        return None
    return dict(min=min(seq), median=float(np.median(seq)), max=max(seq))


def training_overlap(sources, pixels, cases, train):
    heads = {tuple(r["head"]) for r in sources}
    examples = {tuple(e["keys"]) for r in sources for e in r["examples"]}
    defs = {tuple(e["keys"]) for r in sources for e in r["candidates"]}
    free = {
        pixels[v["png"]]
        for c in cases
        for e in c["examples"]
        for v in e["free"].values()
    }
    queries = defs | free
    prior = Counter()
    translations = set()
    seen_heads, seen_examples, seen_inside, input_ink = set(), set(), set(), set()
    head_prefix = {}
    for h in heads:
        head_prefix.setdefault(h[0], set()).add(len(h))
    n = 0
    for r in train:
        n += 1
        h, x, y = (tuple(r[k]) for k in ("head", "example", "gloss"))
        input_ink.update(h)
        input_ink.update(x)
        for i, k in enumerate(x):
            for size in head_prefix.get(k, ()):
                phrase = x[i : i + size]
                if len(phrase) == size and phrase in heads:
                    seen_inside.add(phrase)
        if h in heads:
            seen_heads.add(h)
        if x in examples:
            seen_examples.add(x)
        if y in queries:
            prior[y] += 1
        t = tuple(r.get("translation") or ())
        if t and t in queries:
            translations.add(t)
    exposure = {
        s["id"]: dict(
            head_seen=tuple(s["head"]) in seen_heads,
            head_inside_train_example=tuple(s["head"]) in seen_inside,
            novel_head_glyphs=sum(k not in input_ink for k in s["head"]),
            example_seen=[tuple(x["keys"]) in seen_examples for x in s["examples"]],
            novel_example_glyphs=[
                sum(k not in input_ink for k in x["keys"]) for x in s["examples"]
            ],
        )
        for s in sources
    }
    return (
        prior,
        translations,
        exposure,
        dict(
            train_examples=n,
            head_surfaces_seen=len(seen_heads),
            head_surfaces_inside_train_example=len(seen_inside),
            heads_with_unseen_input_glyph=sum(
                e["novel_head_glyphs"] > 0 for e in exposure.values()
            ),
            example_surfaces_seen=len(seen_examples),
            distinct_candidate_surfaces=len(defs),
            candidate_surfaces_seen_as_train_gloss=len(defs & prior.keys()),
            candidate_surfaces_seen_as_train_translation=len(defs & translations),
        ),
    )


def evaluate(cases, sources, refs, pixels, train):
    require(
        [r["id"] for r in refs] == [c["id"] for c in cases], "Reference order changed"
    )
    prior, translations, exposure, overlap = training_overlap(
        sources, pixels, cases, train
    )
    ledger = []
    for c, src, r in zip(cases, sources, refs, strict=True):
        page = c["candidates"]
        targets = r["targets"]
        require(
            len(targets) == 2
            and len(set(targets)) == 2
            and all(
                isinstance(t, int) and not isinstance(t, bool) and 0 <= t < len(page)
                for t in targets
            ),
            "Attached senses missing, repeated or outside inventory",
        )
        seq = [pixels[p["png"]] for p in page]
        counts = [prior[p] for p in seq]
        count_prior = int(np.argmax(counts))
        rows = []
        for i, (q, t) in enumerate(zip(c["examples"], targets, strict=True)):
            other = c["examples"][1 - i]
            selected = {a: v["index"] for a, v in q["choices"].items()}
            selected.update(
                exchange=other["choices"]["calibrated"]["index"],
                count_prior=count_prior,
            )
            margins = {
                a: q["scores"][a][t]
                - max(v for j, v in enumerate(q["scores"][a]) if j != t)
                for a in ("conditional", "calibrated")
            }
            floating = {}
            for a, f in (
                q["free"] | {"exchange": other["free"]["conditioned"]}
            ).items():
                answer = pixels[f["png"]]
                floating[a] = dict(
                    **f,
                    words=sum(
                        k != SPACE and (j == 0 or answer[j - 1] == SPACE)
                        for j, k in enumerate(answer)
                    ),
                    exact=free_exact(answer, seq[t], f["stop"]),
                    visually_exact=answer == seq[t],
                    train_gloss=prior[answer] > 0,
                    train_translation=answer in translations,
                )
            rows.append(
                dict(
                    id=q["id"],
                    target=t,
                    selected=selected,
                    free=floating,
                    margins=margins,
                    trained_gloss=bool(counts[t]),
                    image_encoding_differences={
                        a: v["png"] != page[v["index"]]["png"]
                        for a, v in q["choices"].items()
                    },
                )
            )
        ledger.append(
            dict(
                id=c["id"],
                targets=targets,
                source_locators=r.get("locators"),
                exposure=exposure[c["id"]],
                candidate_count=len(page),
                candidate_lengths=list(map(len, seq)),
                candidate_words=[len(p["text"].split()) for p in src["candidates"]],
                training_counts=counts,
                discrimination=discrimination(
                    [q["scores"]["conditional"] for q in c["examples"]], targets
                ),
                examples=rows,
            )
        )
    return ledger, overlap


def summarize(ledger, overlap):
    n = len(ledger)
    draws = np.random.Generator(np.random.PCG64(47021)).integers(
        n, size=(10000, n), dtype=np.int32
    )
    result = dict(headwords=n, examples=2 * n, training_overlap=overlap)
    result["candidate_count_distribution"] = dict(
        Counter(r["candidate_count"] for r in ledger)
    )
    result["example_position_attachment"] = dict(
        Counter(
            f"{r['candidate_count']}:{j}:{t}"
            for r in ledger
            for j, t in enumerate(r["targets"])
        )
    )
    result["candidate_tile_lengths"] = lengths(
        [x for r in ledger for x in r["candidate_lengths"]]
    )
    result["candidate_word_lengths"] = lengths(
        [x for r in ledger for x in r["candidate_words"]]
    )
    result["attached_tile_lengths"] = lengths(
        [r["candidate_lengths"][t] for r in ledger for t in r["targets"]]
    )
    result["attached_word_lengths"] = lengths(
        [r["candidate_words"][t] for r in ledger for t in r["targets"]]
    )
    result["attached_train_gloss_instances"] = sum(
        e["trained_gloss"] for r in ledger for e in r["examples"]
    )
    d = np.asarray([r["discrimination"] for r in ledger])
    result["discrimination"] = bootstrap_mean(d, draws) | dict(
        positive=int((d > 1e-12).sum()),
        negative=int((d < -1e-12).sum()),
        tied=int((np.abs(d) <= 1e-12).sum()),
    )
    result["margins"] = {
        a: bootstrap_mean(
            [sum(e["margins"][a] for e in r["examples"]) / 2 for r in ledger], draws
        )
        for a in ("conditional", "calibrated")
    }
    specimen_ids = {}
    for mode, primary, options in (
        ("choice", "calibrated", (*CHOICES, "exchange", "count_prior")),
        ("free", "conditioned", (*FREE, "exchange")),
    ):
        arms, flags = {}, {}
        for a in options:
            correct = np.array(
                [
                    [
                        e["selected"][a] == e["target"]
                        if mode == "choice"
                        else e["free"][a]["exact"]
                        for e in r["examples"]
                    ]
                    for r in ledger
                ]
            )
            flags[a] = correct
            head_totals = correct.sum(axis=1)
            rec = dict(
                individual=int(correct.sum()),
                by_position=correct.sum(axis=0).tolist(),
                zero=int((head_totals == 0).sum()),
                one=int((head_totals == 1).sum()),
                both=int((head_totals == 2).sum()),
            )
            if mode == "choice":
                table = Counter()
                picked, words = [], []
                same = reversed_pairs = 0
                for r in ledger:
                    choices = [e["selected"][a] for e in r["examples"]]
                    same += choices[0] == choices[1]
                    reversed_pairs += choices == r["targets"][::-1]
                    for t, j in zip(r["targets"], choices, strict=True):
                        table[f"{r['candidate_count']}:{t}:{j}"] += 1
                        picked.append(r["candidate_lengths"][j])
                        words.append(r["candidate_words"][j])
                rec.update(
                    same_choice=same,
                    both_reversed=reversed_pairs,
                    count_target_choice=dict(table),
                    selected_lengths=lengths(picked),
                    selected_word_lengths=lengths(words),
                    encoding_only=sum(
                        e["image_encoding_differences"].get(a, False)
                        for r in ledger
                        for e in r["examples"]
                    ),
                )
            else:
                outs = [e["free"][a] for r in ledger for e in r["examples"]]
                rec.update(
                    stops=dict(Counter(e["stop"] for e in outs)),
                    blanks=sum(e["length"] == 0 for e in outs),
                    lengths=lengths([e["length"] for e in outs]),
                    word_lengths=lengths([e["words"] for e in outs]),
                    verbatim_training_gloss=sum(e["train_gloss"] for e in outs),
                )
            arms[a] = rec
        pairs = {
            a: paired(flags[primary], flags[a], draws) for a in options if a != primary
        }
        result[mode] = dict(arms=arms, paired=pairs)
        full = flags[primary].all(axis=1)
        for label, mask in (("first_correct", full), ("first_failure", ~full)):
            specimen_ids[mode + "_" + label] = next(
                (r["id"] for r, ok in zip(ledger, mask) if ok), None
            )
        if mode == "choice":
            result["discrimination"]["positive_without_both"] = int(
                ((d > 1e-12) & ~full).sum()
            )
            result["discrimination"]["nonpositive_with_both"] = int(
                ((d <= 0) & full).sum()
            )
            incidental = np.array(
                [r["exposure"]["head_inside_train_example"] for r in ledger]
            )
            result["calibrated_by_head_exposure"] = {
                group: dict(heads=int(mask.sum()), both=int(full[mask].sum()))
                for group, mask in (
                    ("inside_training_usage", incidental),
                    ("absent_from_training_usages", ~incidental),
                )
            }
            other = flags["lexical"].all(axis=1)
            for label, mask in (
                ("first_gain", full & ~other),
                ("first_loss", other & ~full),
            ):
                specimen_ids["vs_lexical_" + label] = next(
                    (r["id"] for r, ok in zip(ledger, mask) if ok), None
                )
            result["selection_criterion"] = bool(
                n >= 32
                and pairs["lexical"]["both_rate"]["ci95"][0] > 0
                and arms[primary]["both"]
                > max(arms[k]["both"] for k in ("head_only", "first", "count_prior"))
            )
    result["specimen_ids"] = specimen_ids
    return result


def verify_text(text, sequence, readings):
    require(
        len(text) == len(sequence)
        and all(ch in readings.get(k, ()) for ch, k in zip(text, sequence)),
        "Source transcription does not reproduce the pictured cells",
    )


def readback(seq, readings):
    parts = []
    for k in seq:
        alternatives = readings.get(k)
        require(
            alternatives and all(len(ch) == 1 for ch in alternatives),
            "Unidentified output ink",
        )
        parts.append(
            alternatives[0]
            if len(alternatives) == 1
            else "⟦" + "|".join(alternatives) + "⟧"
        )
    return "".join(parts)


def authenticate(gen, freeze_sha):
    from scripts.etym import prepare_kaikki_chinese_senses as data

    require(
        DIGEST.fullmatch(freeze_sha) and hashfile(gen / "freeze.json") == freeze_sha,
        "Expected the independently confirmed production seal",
    )
    seal = read(gen / "freeze.json")
    require(
        hashfile(data.RECEIPT) == PREPARATION_SHA, "Unbound Kaikki preparation receipt"
    )
    files = seal.get("files", {})
    for name, key in (
        ("emissions.json", "emissions_sha256"),
        ("pixels.zip", "pixels_sha256"),
    ):
        expected = files.get(name, seal.get(key))
        require(expected and hashfile(gen / name) == expected, f"Changed frozen {name}")
    bindings = seal["bindings"]
    require(
        bindings.get(str(data.RECEIPT.relative_to(ROOT))) == PREPARATION_SHA,
        "Freeze does not bind the accepted corpus",
    )
    for path, h in bindings.items():
        require(hashfile(ROOT / path) == h, f"Changed production binding {path}")
    sources = list(data.dev_sources())
    manifest = read(gen / "emissions.json")
    cases = manifest["cases"]
    pixels = read_pixels(gen / "pixels.zip")
    require(
        len(cases) == seal["heads"] and len(pixels) == manifest["pngs"],
        "Frozen cohort or PNG count differs",
    )
    verify_inputs(cases, sources, pixels)
    readings = data.readings()
    for s, c in zip(sources, cases, strict=True):
        verify_text(s["head_text"], pixels[c["head"]], readings)
        for kind in ("examples", "candidates"):
            for v, o in zip(s[kind], c[kind], strict=True):
                verify_text(v["text"], pixels[o["png"]], readings)
        for e in c["examples"]:
            for f in e["free"].values():
                readback(pixels[f["png"]], readings)
    return cases, sources, pixels, readings


def specimen_archive(path, original, summary, ledger, cases, sources, pixels, readings):
    byid = {c["id"]: (c, s, r) for c, s, r in zip(cases, sources, ledger, strict=True)}
    memory = io.BytesIO()
    with ZipFile(original) as src, ZipFile(memory, "w") as out:
        for label, ident in summary["specimen_ids"].items():
            if ident is None:
                continue
            case, s, r = byid[ident]
            names = {"head": case["head"]}
            for j, p in enumerate(case["candidates"]):
                names[f"candidate_{j}"] = p["png"]
            for j, e in enumerate(case["examples"]):
                names[f"example_{j}"] = e["png"]
                for a, ix in r["examples"][j]["selected"].items():
                    names[f"example_{j}_choice_{a}"] = (
                        e["choices"][a]["png"]
                        if a in e["choices"]
                        else case["candidates"][ix]["png"]
                    )
                for a, f in r["examples"][j]["free"].items():
                    names[f"example_{j}_free_{a}"] = f["png"]
            for name, h in names.items():
                out.writestr(ZipInfo(label + "/" + name + ".png"), src.read(h + ".png"))
            info = dict(
                id=ident,
                head=s["head_text"],
                source_history="https://en.wiktionary.org/wiki/Special:PageHistory/"
                + quote(s["head_text"]),
                attribution="English Wiktionary contributors via Kaikki, CC BY-SA 4.0. Selection, normalization and typesetting are adaptations.",
                examples=[e["text"] for e in s["examples"]],
                candidate_definitions=[p["text"] for p in s["candidates"]],
                evaluation=r,
                png_sha256=names,
                readbacks={
                    name: readback(pixels[h], readings) for name, h in names.items()
                },
            )
            out.writestr(ZipInfo(label + "/case.json"), encode(info))
    save(path, memory.getvalue())


def run(gen, dest, freeze_sha):
    from scripts.etym import prepare_kaikki_chinese_senses as data

    cases, sources, pixels, readings = authenticate(gen, freeze_sha)
    ledger, overlap = evaluate(
        cases, sources, list(data.dev_refs()), pixels, data.train()
    )
    result = summarize(ledger, overlap)
    result.update(
        freeze_sha256=freeze_sha,
        preparation_sha256=hashfile(data.RECEIPT),
        verified_unique_pngs=len(pixels),
        native_query_answers=len(cases) * 2 * (len(FREE) + len(CHOICES)),
        derived_arms=["choice.exchange", "choice.count_prior", "free.exchange"],
        panel_ids=sampled_ids(cases),
    )
    output = b"".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        + b"\n"
        for r in ledger
    )
    save(dest / "scores.jsonl.gz", gzip.compress(output, mtime=0))
    specimen_archive(
        dest / "specimens.zip",
        gen / "pixels.zip",
        result,
        ledger,
        cases,
        sources,
        pixels,
        readings,
    )
    result["files"] = {
        name: hashfile(dest / name) for name in ("scores.jsonl.gz", "specimens.zip")
    }
    save(dest / "score.json", encode(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze-sha256", required=True)
    cli.add_argument("--release", type=Path, default=GEN)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.release, args.out, args.freeze_sha256)
