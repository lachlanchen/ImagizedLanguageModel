"""Grade a jointly sealed TLA word reader against the isolated within-old-FIT references."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np

from scripts import assess_visual_usage as a
from scripts.etym import tla_word_reading_data as data
from scripts.reserve_tla_translation import ROOT, checked, decode
from scripts.reserve_tla_word_reading import OUT
from scripts.review_tla_translation import zip_bytes
from scripts.score_tla_translation import gzip_jsonl

RELEASE = ROOT / "references/evidence/tla_word_reading"
FREEZE = RELEASE / "freeze.json"
RES_SHA = "87682d5921f91e1caa76048b6218aa8b86c1ed4c528640a39090bf0ce1627f95"
FIELDS = ("lemma_id", "transliteration", "upos", "grammatical_gloss")
ARMS = ("context", "focal", "majority", "exchanged")
require = a.require


def lines(path):
    with gzip.open(path, "rb") as f:
        return list(map(json.loads, f))


def authenticate(seal):
    freeze = json.loads(checked(FREEZE, seal))
    for root, table in ((ROOT, "bindings"), (RELEASE, "files")):
        for name, h in freeze[table].items():
            require(a.hashfile(root / name) == h, "Changed dependency " + name)
    reg = json.loads(checked(OUT / "reservation.json", RES_SHA))
    require(
        RES_SHA in freeze["bindings"].values()
        and a.hashfile(data.RECEIPT) in freeze["bindings"].values(),
        "Split or projection missing from freeze",
    )
    held = list(
        map(
            json.loads,
            gzip.decompress(
                checked(
                    OUT / "held.sources.jsonl.gz", reg["files"]["held.sources.jsonl.gz"]
                )
            ).splitlines(),
        )
    )
    emitted = lines(RELEASE / "emissions.jsonl.gz")
    bank = {w["id"]: w for c in emitted for w in c["words"]}
    require(len(bank) == reg["held_positions"], "Duplicate or missing focal positions")
    isolated = {}
    with ZipFile(RELEASE / "pixels.zip") as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate PNG member")
        for name in z.namelist():
            require(sha256(z.read(name)).hexdigest() + ".png" == name, "Changed PNG")
        for r, s, c in zip(held, data.inputs(), emitted, strict=True):
            require(
                c["id"] == s.id == r["id"]
                and c["component"] == s.component == r["component"]
                and c["source"] == r["png_sha256"]
                and z.read(c["source"] + ".png") == s.png
                and decode(s.png) == s.source,
                "Source order/pixels differ",
            )
            for v, w, p in zip(c["words"], r["words"], s.words, strict=True):
                require(
                    all(
                        v[k] == w[k]
                        for k in (
                            "id",
                            "position",
                            "word",
                            "start",
                            "end",
                            "form_sha256",
                            "donor_id",
                            "donor_position",
                        )
                    )
                    and p.id == w["id"]
                    and decode(z.read(v["focal_png"] + ".png")) == (p.keys,)
                    and set(v["arms"]) == set(ARMS),
                    "Changed focal address",
                )
                donor = bank.get(v["donor_id"])
                require(
                    v["arms"]["exchanged"]
                    == (donor["arms"]["context"] if donor else None)
                    and (donor is None or donor["form_sha256"] == v["form_sha256"]),
                    "Unregistered context",
                )
                for arm in ARMS[:3]:
                    rec = v["arms"][arm]
                    require(
                        all(
                            rec[k] == v[k]
                            for k in ("position", "word", "start", "end", "form_sha256")
                        )
                        and set(rec["predicted"]) == set(FIELDS),
                        "Invalid prediction address",
                    )
                    if arm != "context":
                        value = (rec["predicted"], rec["joint_map"], rec["marginals"])
                        require(
                            isolated.setdefault((arm, v["form_sha256"]), value)
                            == value,
                            "Focal-only result varies with context",
                        )
    return emitted


def inventory():
    forms = defaultdict(Counter)
    ids = set()
    for line in data.train():
        for w in line.words:
            t = tuple(getattr(w, k) for k in FIELDS)
            forms[w.form_sha256][t] += 1
            ids.add(w.lemma_id)
    return forms, ids


def compare(rows, control):
    groups = defaultdict(list)
    components = defaultdict(list)
    table = Counter(dict(common=0, gains=0, losses=0, neither=0))
    for r in rows:
        if not r["target"]["lemma_id"] or r["arms"][control] is None:
            continue
        x, y = (
            r["arms"][s]["lemma_id"] == r["target"]["lemma_id"]
            for s in ("context", control)
        )
        diff = int(x) - int(y)
        groups[r["line"]].append(diff)
        components[r["component"]].append(diff)
        table[("neither", "losses", "gains", "common")[2 * int(x) + int(y)]] += 1
    result = dict(words=sum(table.values()), table=table)
    for label, blocks in (("source", groups), ("component", components)):
        rates = np.asarray([np.mean(blocks[k]) for k in sorted(blocks, key=str.encode)])
        if not len(rates):
            result[label] = dict(n=0, delta=None, ci95=None)
            continue
        rng = np.random.Generator(np.random.PCG64(20261210))
        draws = np.concatenate(
            [rng.choice(rates, (200, len(rates))).mean(axis=1) for _ in range(50)]
        )
        result[label] = dict(
            n=len(rates),
            delta=float(rates.mean()),
            ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    return result


def counts(rows, arm, field):
    valid = [r for r in rows if r["arms"][arm] is not None and r["target"][field]]
    answered = sum(r["arms"][arm][field] is not None for r in valid)
    correct = sum(r["arms"][arm][field] == r["target"][field] for r in valid)
    byline = defaultdict(list)
    for r in valid:
        byline[r["line"]].append(r["arms"][arm][field] == r["target"][field])
    return dict(
        enrolled=len(rows),
        donor_or_ordinary=sum(r["arms"][arm] is not None for r in rows),
        annotated=sum(bool(r["target"][field]) for r in rows),
        eligible=len(valid),
        answered=answered,
        correct=correct,
        source_macro=np.mean([np.mean(v) for v in byline.values()]) if byline else None,
    )


def contrast(rows):
    by_form = defaultdict(list)
    for r in rows:
        if r["target"]["lemma_id"]:
            by_form[r["form"]].append(r)
    pairs = []
    for group in by_form.values():
        used = set()
        for i, r in enumerate(group):
            if i in used:
                continue
            j = next(
                (
                    j
                    for j in range(i + 1, len(group))
                    if j not in used
                    and group[j]["target"]["lemma_id"] != r["target"]["lemma_id"]
                    and group[j]["source"] != r["source"]
                ),
                None,
            )
            if j is not None:
                used.update((i, j))
                pairs.append((r, group[j]))
    result = []
    for arow, brow in pairs:
        values = {}
        for arm in ("context", "focal", "majority", "pair_swap"):
            pred = (
                (brow["arms"]["context"], arow["arms"]["context"])
                if arm == "pair_swap"
                else (arow["arms"][arm], brow["arms"][arm])
            )
            correct = sum(
                r["target"]["lemma_id"] == a["lemma_id"]
                for r, a in zip((arow, brow), pred, strict=True)
            )
            values[arm] = correct
        result.append(
            dict(
                ids=[arow["id"], brow["id"]],
                form=arow["form"],
                components=[arow["component"], brow["component"]],
                sources=[arow["line"], brow["line"]],
                both_readings_in_fit=arow["reading_seen"] and brow["reading_seen"],
                targets=[arow["target"]["lemma_id"], brow["target"]["lemma_id"]],
                correct_members=values,
            )
        )
    return result, sum(
        len({r["target"]["lemma_id"] for r in g}) > 1 for g in by_form.values()
    )


def summarize(rows):
    byline = defaultdict(list)
    for r in rows:
        byline[r["line"]].append(r)
    subsets = {"all": rows}
    for group in ("unseen_form", "one_fit_id", "multiple_fit_ids"):
        subsets[group] = [r for r in rows if r["stratum"] == group]
    subs = subsets["multiple_fit_ids"]
    shared = [r for r in subs if r["arms"]["exchanged"] is not None]
    subsets["shared_ambiguous"] = shared
    tables = {}
    for label, part in subsets.items():
        tables[label] = dict(
            words=len(part),
            fields={f: {arm: counts(part, arm, f) for arm in ARMS} for f in FIELDS},
            lemma_comparisons={arm: compare(part, arm) for arm in ARMS[1:]},
        )
    lower = [
        v["source"]["ci95"]
        for v in tables["shared_ambiguous"]["lemma_comparisons"].values()
    ]
    lower.append(
        tables["multiple_fit_ids"]["lemma_comparisons"]["focal"]["source"]["ci95"]
    )
    whole = {}
    for arm in ARMS:
        available = [
            v for v in byline.values() if all(r["arms"][arm] is not None for r in v)
        ]
        metrics = {}
        for name, fields in (
            *((k, (k,)) for k in FIELDS),
            ("lemma_pos_morph", ("lemma_id", "upos", "grammatical_gloss")),
        ):
            eligible = [
                v
                for v in available
                if all(all(r["target"][f] for f in fields) for r in v)
            ]
            metrics[name] = dict(
                enrolled_lines=len(byline),
                eligible_lines=len(eligible),
                correct=sum(
                    all(
                        all(r["arms"][arm][f] == r["target"][f] for f in fields)
                        for r in v
                    )
                    for v in eligible
                ),
            )
        whole[arm] = metrics
    pairs, distinct = contrast(rows)
    diagnostics = {}
    for key, sel in (
        ("all", pairs),
        ("both_readings_in_fit", [v for v in pairs if v["both_readings_in_fit"]]),
    ):
        diagnostics[key] = dict(
            pairs=len(sel),
            realized_forms=len({v["form"] for v in sel}),
            sources=len({x for v in sel for x in v["sources"]}),
            components=len({x for v in sel for x in v["components"]}),
            counts={
                arm: dict(
                    sorted(Counter(v["correct_members"][arm] for v in sel).items())
                )
                for arm in ("context", "focal", "majority", "pair_swap")
            },
        )
    return dict(
        strata=tables,
        whole=whole,
        passes=all(v and v[0] > 0 for v in lower),
        available_contrasting_forms=distinct,
        contrast=diagnostics,
    ), pairs


def main(seal):
    emissions = authenticate(seal)
    forms, ids = inventory()
    dictionary = data.dictionary()
    refs = data.references(freeze_path=FREEZE, freeze_sha256=seal)
    rows = []
    for c, gold in zip(emissions, refs, strict=True):
        require(c["id"] == gold.id, "Unaligned reference")
        for w, g in zip(c["words"], gold.words, strict=True):
            require(
                w["id"] == g.id and g.form_sha256 == w["form_sha256"],
                "Incorrect reference slot",
            )
            t = {k: getattr(g, k) for k in FIELDS}
            observed = {v[0] for v in forms[g.form_sha256]}
            arms = {}
            joint = {}
            for mode, v in w["arms"].items():
                arms[mode] = v["predicted"] if v else None
                joint[mode] = v["joint_map"] if v else None
                if v:
                    require(
                        v["dictionary"] == dictionary.get(v["predicted"]["lemma_id"]),
                        "Inconsistent dictionary provenance",
                    )
                    require(
                        Counter(
                            {tuple(i["analysis"]): i["count"] for i in v["candidates"]}
                        )
                        == forms[g.form_sha256]
                        and len(v["candidates"]) == len(forms[g.form_sha256]),
                        "Incomplete or label-leaking form analyses",
                    )
                    require(
                        v["predicted"]["lemma_id"] in observed
                        if observed
                        else v["predicted"]["lemma_id"] is None,
                        "Outside inner-FIT form inventory",
                    )
            rows.append(
                dict(
                    id=w["id"],
                    line=gold.id,
                    component=gold.component,
                    source=c["source"],
                    focal=w["focal_png"],
                    slot=w["word"],
                    start=w["start"],
                    end=w["end"],
                    donor=w["donor_id"],
                    form=g.form_sha256,
                    target=t,
                    stratum="unseen_form"
                    if not observed
                    else "one_fit_id"
                    if len(observed) == 1
                    else "multiple_fit_ids",
                    reading_seen=t["lemma_id"] in observed,
                    id_in_fit=t["lemma_id"] in ids,
                    arms=arms,
                    joint=joint,
                    dictionary_status=data.lookup(t["lemma_id"], dictionary)["status"],
                )
            )
    result, pairs = summarize(rows)
    result["fit_exposure"] = dict(
        reading_seen=sum(r["reading_seen"] for r in rows),
        id_seen=sum(r["id_in_fit"] for r in rows),
    )
    result["dictionary_status"] = dict(Counter(r["dictionary_status"] for r in rows))
    result["strict_dictionary"] = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arms"][arm] is not None]
        displayed = [
            r
            for r in selected
            if data.lookup(r["arms"][arm]["lemma_id"], dictionary)["status"] == "german"
        ]
        result["strict_dictionary"][arm] = dict(
            eligible=len(selected),
            mapped_target=sum(r["dictionary_status"] == "german" for r in selected),
            displayed=len(displayed),
            correct_lemma_and_entry=sum(
                r["arms"][arm]["lemma_id"] == r["target"]["lemma_id"] for r in displayed
            ),
        )
    result["joint_map"] = {
        arm: dict(
            eligible=sum(r["arms"][arm] is not None for r in rows),
            correct=sum(
                r["joint"][arm] == [r["target"][k] for k in FIELDS] for r in rows
            ),
        )
        for arm in ARMS
    }
    specs = {}
    members = {}
    with ZipFile(RELEASE / "pixels.zip") as z:
        for control in ARMS[1:]:
            for label, wanted in (("gain", 1), ("loss", -1)):
                row = next(
                    (
                        r
                        for r in rows
                        if r["arms"][control] is not None
                        and int(
                            r["target"]["lemma_id"] == r["arms"]["context"]["lemma_id"]
                        )
                        - int(r["target"]["lemma_id"] == r["arms"][control]["lemma_id"])
                        == wanted
                    ),
                    None,
                )
                key = label + "_vs_" + control
                specs[key] = row
                if row:
                    for role in ("source", "focal"):
                        members[key + "/" + role + ".png"] = z.read(row[role] + ".png")
    files = {
        "scores.jsonl.gz": gzip_jsonl(rows),
        "contrast.jsonl.gz": gzip_jsonl(pairs),
        "specimens.zip": zip_bytes(members),
        "specimens.json": a.encode(specs),
    }
    for name, b in files.items():
        a.save(OUT / name, b)
    result.update(
        files={name: a.hashfile(OUT / name) for name in files}, freeze_sha256=seal
    )
    a.save(OUT / "result.json", a.encode(result))
    print("Primary decision", result["passes"], a.hashfile(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    main(p.parse_args().freeze_sha256)
