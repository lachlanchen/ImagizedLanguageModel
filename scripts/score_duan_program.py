"""Authenticate six optical writing arms, then score the complete development cohort."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
import regex
from ilm.visual_lm import duan_page as raster
from scripts import duan_program_panel as panel
from scripts.etym import (
    prepare_duan_commentary as data,
    prepare_duan_copy_fields as fields,
)
from scripts.etym.duan_pronunciation_sources import source_index
from scripts.score_duan_glyph_writer import read_keys

ARMS = panel.ARMS
WORK = data.ROOT / "artifacts/duan_spelling_program/emission"
PUBLIC = data.ROOT / "references/evidence/duan_spelling_program"
NUMBERS = "一二三四五六七八九十廿卅〇零兩百"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bound(path, h):
    check(data.hashfile(path) == h, f"Changed {path}")


def parse(seq, cut, group, numerals, han):
    spells = set()
    for i in range(2, len(seq)):
        if seq[i] == cut and seq[i - 2] in han and seq[i - 1] in han:
            spells.add(tuple(seq[i - 2 : i]))
    rhymes = set()
    start = 0
    for i, key in enumerate(seq):
        if key in numerals:
            continue
        if key == group and i > start:
            rhymes.add(tuple(seq[start:i]))
        start = i + 1
    return spells, rhymes


def grade_facet(ref, found, spelling=False):
    if len(ref) != 1:
        return "no_target" if not ref else "multiple_targets"
    if not found:
        return "missing"
    if len(found) > 1:
        return "multiple_predictions"
    if ref == found:
        return "correct"
    if spelling:
        (target,) = ref
        (out,) = found
        if target[0] == out[0]:
            return "upper_only"
        if target[1] == out[1]:
            return "lower_only"
    return "wrong"


def complete(output, stop, refs):
    return stop in ("eos", "program_end") and output in refs


def verified(directory, expected):
    from scripts import run_duan_program as producer

    sealpath = directory / "freeze.json"
    bound(sealpath, expected)
    seal = json.loads(sealpath.read_bytes())
    check(seal["bindings"] == producer.bindings(), "Changed generator bindings")
    bound(producer.MODEL, seal["model_sha256"])
    bound(producer.MODEL.parent / "fit.json", seal["fit_sha256"])
    for name in ("pixels.zip", "emissions.json"):
        bound(directory / name, seal["files"][name])
    manifest = json.loads((directory / "emissions.json").read_bytes())
    cases = manifest["cases"]
    bound(
        fields.RECEIPT,
        "4fe4cc899cbba08a1c3a1f3872c59454dcd5a5b12ec06cf6904663a0aac5994c",
    )
    bound(
        producer.MODEL.parent / "programs.jsonl.gz",
        manifest["program_catalogue_sha256"],
    )
    catalogue = list(data.read_rows(producer.MODEL.parent / "programs.jsonl.gz"))
    sources, _ = fields.sources("dev")
    check(
        len(cases) == len(sources) == 1026 and panel.select(cases) == panel.reserve(),
        "Incomplete or altered roster",
    )
    first_entry = {}
    for s in sources:
        first_entry.setdefault(s["headword"], s["entry_id"])
    used = set()
    with ZipFile(directory / "pixels.zip") as z:
        pixels = {}
        for name in z.namelist():
            b = z.read(name)
            key = sha256(b).hexdigest()
            check(name == key + ".png" and key not in pixels, "Incorrect image address")
            pixels[key] = read_keys(b)
    for row, src in zip(cases, sources, strict=True):
        check(
            all(
                row[k] == src[k]
                for k in (
                    "id",
                    "entry_id",
                    "headword",
                    "index",
                    "ordinal",
                    "field_status",
                    "exchanged_status",
                    "donor_headword",
                )
            ),
            "Changed source metadata",
        )
        check(
            row["donor_entry_id"] == first_entry[src["donor_headword"]],
            "Donor entry mismatch",
        )
        check(
            (row["field"], row["exchanged_field"])
            == (src["field_png"], src["exchanged_png"]),
            "Incorrect original/exchanged field PNG",
        )
        for kind, expected_keys in [
            ("source", src["keys"]),
            ("field", src["field"]),
            ("exchanged_field", src["exchanged_field"]),
        ]:
            used.add(row[kind])
            check(
                pixels[row[kind]] == tuple(expected_keys), "Wrong pictured source cells"
            )
        check(set(row["arms"]) == set(ARMS), "Missing arm")
        for arm, v in row["arms"].items():
            seq = pixels[v["png"]]
            used.add(v["png"])
            check(
                seq == tuple(v["sequence"]) and len(seq) <= 256,
                "Incorrect emitted glyph sequence",
            )
            if arm == "prior":
                check(
                    v["stop"] == ("cap" if len(seq) == 256 else "eos")
                    and v["program_index"] is None
                    and v["field_mode"] == "none",
                    "Incorrect prior stop/program",
                )
            else:
                check(
                    v["stop"] == "program_end"
                    and isinstance(v["program_index"], int)
                    and len(v["program_sha256"]) == 64,
                    "Incorrect program end",
                )
                field = pixels[
                    row[
                        "exchanged_field"
                        if arm in ("exchanged", "slot_swap")
                        else "field"
                    ]
                ]
                program = catalogue[v["program_index"]]
                check(
                    program["sha256"] == v["program_sha256"]
                    and program["index"] == v["program_index"],
                    "Selected program identity mismatch",
                )
                expanded, offsets = [], []
                for instruction in program["instructions"]:
                    if instruction is None:
                        offsets.append(len(expanded))
                        expanded.extend(field or program["fallback"])
                    else:
                        expanded.append(instruction)
                slots = v["slot_positions"]
                check(
                    tuple(expanded) == seq and slots == offsets,
                    "Frozen output differs from full program execution",
                )
                check(
                    v["field_mode"]
                    == (("copied" if field else "fallback") if slots else "literal"),
                    "Field mode inconsistent with trace",
                )
                check(
                    all(0 <= j < len(seq) - 1 for j in slots)
                    and all(b >= a + 2 for a, b in zip(slots, slots[1:])),
                    "Invalid slot offsets",
                )
                if slots and field:
                    check(
                        all(seq[j : j + 2] == field for j in slots),
                        "Emitted slot differs from supplied pixels",
                    )
        check(
            row["arms"]["slot_swap"]["program_sha256"]
            == row["arms"]["learned"]["program_sha256"],
            "Fixed-program exchange changed program",
        )
    check(used == set(pixels), "Unused or omitted archived image")
    return cases, pixels


@dataclass
class References:
    linked: dict
    train_notes: set
    train_lemmas: set
    train_spells: set
    symbols: dict
    labels: dict
    raw_dev: dict
    han: set

    def facets(self, seq):
        return parse(
            seq,
            self.symbols["切"],
            self.symbols["部"],
            {self.symbols[c] for c in NUMBERS},
            self.han,
        )

    def text(self, seq):
        def label(k):
            vals = self.labels[k]
            return vals[0] if len(vals) == 1 else "[" + "/".join(vals) + "]"

        return "".join(label(k) for k in seq)


def references():
    bound(data.SOURCE, data.SOURCE_HASH)
    bound(data.FONT, data.FONT_HASH)
    allowed = {}
    for split in ("train", "dev"):
        for row in data.read_rows(data._bound(split + ".sources.jsonl.gz")):
            allowed[row["raw_row"]] = (split, row["id"])
    alphabet = set(NUMBERS + "部切。")
    raw_dev = {}
    with gzip.open(data.SOURCE, "rb") as f:
        for i, line in enumerate(f):
            if i not in allowed:
                continue
            split, eid = allowed[i]
            entry = json.loads(line)
            check(eid == "duan/" + str(entry["id"]), "Physical source ordinal mismatch")
            if split == "dev":
                raw_dev[eid] = entry
            for n in entry["notes"]:
                alphabet.update(data.normalize(n["text"]) + data.normalize(n["note"]))
    heads = {r["char"] for r in raw_dev.values()}
    for opts in source_index(fields.DICTIONARY, heads).values():
        for spelling in opts:
            alphabet.update(spelling)
    codes, bank, *_ = data.make_palette([{"pairs": [("".join(sorted(alphabet)), "")]}])
    symbols = {c: raster.tile_key(bank[idx]) for c, idx in codes.items()}
    labels = defaultdict(list)
    for c, k in symbols.items():
        labels[k].append(c)
    han = {k for c, k in symbols.items() if regex.fullmatch(r"\p{Script=Han}", c)}
    out = References(
        defaultdict(list), set(), set(), set(), symbols, dict(labels), raw_dev, han
    )
    for e in data.load("train"):
        for n in e["notes"]:
            seq = tuple(n["query"])
            out.train_notes.add(seq)
            out.train_lemmas.add(tuple(e["clauses"][n["target"]]))
            out.train_spells.update(out.facets(seq)[0])
    for e in data.load("dev"):
        for n in e["notes"]:
            seq = tuple(n["query"])
            j = int(n["id"].rsplit("/", 1)[1])
            spelling = data.normalize(raw_dev[e["id"]]["notes"][j]["note"])
            check(
                tuple(symbols[ch] for ch in spelling) == seq,
                "Original note and authenticated pixels disagree",
            )
            out.linked[f"{e['id']}/clause/{n['target']}"].append(
                (n["id"], seq, spelling)
            )
    check(
        sum(map(len, out.linked.values())) == 891, "Incomplete development note links"
    )
    return out


def paired(rows, field, arm):
    groups = defaultdict(list)
    table = Counter()
    for r in rows:
        a, b = r["arms"]["learned"][field], r["arms"][arm][field]
        table[bool(a), bool(b)] += 1
        groups[r["headword"]].append(int(a) - int(b))
    if not rows:
        return dict(n=0)
    means = np.array([np.mean(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(20261204)
    draws = np.concatenate(
        [
            means[rng.integers(len(means), size=(100, len(means)))].mean(1)
            for _ in range(100)
        ]
    )
    return dict(
        n=len(rows),
        heads=len(means),
        both=table[1, 1],
        gains=table[1, 0],
        losses=table[0, 1],
        neither=table[0, 0],
        headword_difference=means.mean(),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def evaluate(cases, pixels, refs):
    clauses, links = [], []
    for r in cases:
        attached = refs.linked[r["id"]]
        seqs = {s for _, s, _ in attached}
        cr = dict(
            id=r["id"],
            headword=r["headword"],
            references=[i for i, _, _ in attached],
            seen_lemma=pixels[r["source"]] in refs.train_lemmas,
            arms={},
        )
        parsed = {}
        for name, v in r["arms"].items():
            seq = pixels[v["png"]]
            exact = complete(seq, v["stop"], seqs)
            parsed[name] = refs.facets(seq)
            s, d = parsed[name]
            field = pixels[r["field"]]
            donor = pixels[r["exchanged_field"]]
            cr["arms"][name] = dict(
                exact=exact,
                novel=seq not in refs.train_notes,
                empty=not seq,
                stop=v["stop"],
                mode=v["field_mode"],
                matches_field=bool(field) and s == {field},
                matches_donor=bool(donor) and s == {donor},
                final_period=bool(seq) and seq[-1] == refs.symbols["。"],
            )
        cr["fields_distinct_available"] = bool(field and donor and field != donor)
        cr["original_available"] = bool(field)
        cr["exchanged_available"] = bool(donor)
        for arm in ("exchanged", "slot_swap", "lemma_only"):
            learn, other = r["arms"]["learned"], r["arms"][arm]
            cr[arm + "_changes"] = dict(
                output=learn["png"] != other["png"],
                program=learn["program_sha256"] != other["program_sha256"],
                spelling=parsed["learned"][0] != parsed[arm][0],
                division=parsed["learned"][1] != parsed[arm][1],
            )
        clauses.append(cr)
        for ident, seq, _ in attached:
            ts, td = refs.facets(seq)
            lr = dict(
                id=ident,
                clause_id=r["id"],
                headword=r["headword"],
                spelling_count=len(ts),
                division_count=len(td),
                seen_spelling=next(iter(ts)) in refs.train_spells
                if len(ts) == 1
                else None,
                arms={},
            )
            for name, (s, d) in parsed.items():
                a = grade_facet(ts, s, True)
                b = grade_facet(td, d)
                v = r["arms"][name]
                lr["arms"][name] = dict(
                    spelling=a,
                    division=b,
                    spell_ok=a == "correct",
                    rhyme_ok=b == "correct",
                    both=a == b == "correct",
                    exact=complete(pixels[v["png"]], v["stop"], {seq}),
                )
            links.append(lr)
    return clauses, links


def summary(cases, clauses, links, refs):
    attached = [r for r in clauses if r["references"]]
    spell = [r for r in links if r["spelling_count"] == 1]
    rhyme = [r for r in links if r["division_count"] == 1]
    joint = [r for r in spell if r["division_count"] == 1]
    changed = [r for r in clauses if r["fields_distinct_available"]]

    def counts(rows, name, key):
        return sum(r["arms"][name][key] for r in rows)

    strata = dict(
        all=clauses,
        referenced=attached,
        seen_lemma=[r for r in clauses if r["seen_lemma"]],
        unseen_lemma=[r for r in clauses if not r["seen_lemma"]],
        referenced_seen=[r for r in attached if r["seen_lemma"]],
        referenced_unseen=[r for r in attached if not r["seen_lemma"]],
    )
    arms = {}
    for name in ARMS:
        novel = [r for r in clauses if r["arms"][name]["novel"]]
        successes = [r for r in clauses if r["arms"][name]["exact"]]
        unique = {c["arms"][name]["png"] for c in cases}
        novel_images = {
            c["arms"][name]["png"]
            for c, r in zip(cases, clauses, strict=True)
            if r["arms"][name]["novel"]
        }
        arms[name] = dict(
            exact={s: counts(rows, name, "exact") for s, rows in strata.items()},
            note_links_exact=counts(links, name, "exact"),
            novel=len(novel),
            verbatim_train=len(clauses) - len(novel),
            distinct_outputs=len(unique),
            distinct_novel=len(novel_images),
            novel_ended=sum(r["arms"][name]["stop"] != "cap" for r in novel),
            exact_novel=counts(successes, name, "novel"),
            exact_verbatim=len(successes) - counts(successes, name, "novel"),
            empty=counts(clauses, name, "empty"),
            final_period=counts(clauses, name, "final_period"),
            endings=dict(Counter(r["arms"][name]["stop"] for r in clauses)),
            field_execution=dict(Counter(r["arms"][name]["mode"] for r in clauses)),
            spelling=dict(Counter(r["arms"][name]["spelling"] for r in spell)),
            division=dict(Counter(r["arms"][name]["division"] for r in rhyme)),
            both=counts(joint, name, "both"),
            spelling_exact_on_train_seen=counts(
                [r for r in spell if r["seen_spelling"]], name, "spell_ok"
            ),
            spelling_exact_on_train_unseen=counts(
                [r for r in spell if not r["seen_spelling"]], name, "spell_ok"
            ),
            whole_exact_on_train_seen_spelling=counts(
                [r for r in spell if r["seen_spelling"]], name, "exact"
            ),
            whole_exact_on_train_unseen_spelling=counts(
                [r for r in spell if not r["seen_spelling"]], name, "exact"
            ),
            follows_original_on_different_fields=counts(changed, name, "matches_field"),
            follows_donor_on_different_fields=counts(changed, name, "matches_donor"),
        )
    pairs = {}
    for group, rows, key in (
        ("all", clauses, "exact"),
        ("referenced", attached, "exact"),
        ("spelling", spell, "spell_ok"),
        ("division", rhyme, "rhyme_ok"),
        ("both", joint, "both"),
    ):
        pairs[group] = {a: paired(rows, key, a) for a in ARMS[1:]}
    gates = dict(
        whole_over_prior=pairs["all"]["prior"]["gains"]
        > pairs["all"]["prior"]["losses"],
        whole_over_global=pairs["all"]["global"]["gains"]
        > pairs["all"]["global"]["losses"],
        spelling_over_exchange=pairs["spelling"]["exchanged"]["gains"]
        > pairs["spelling"]["exchanged"]["losses"],
    )
    return dict(
        denominators={s: len(r) for s, r in strata.items()}
        | dict(
            entries=len({r["entry_id"] for r in cases}),
            headwords=len({r["headword"] for r in cases}),
            links=len(links),
            unique_spelling=len(spell),
            unique_division=len(rhyme),
            both_unique=len(joint),
            train_seen_spelling=sum(r["seen_spelling"] for r in spell),
            train_unseen_spelling=sum(not r["seen_spelling"] for r in spell),
            spelling_cardinality=dict(Counter(r["spelling_count"] for r in links)),
            division_cardinality=dict(Counter(r["division_count"] for r in links)),
            two_available_different_fields=len(changed),
            original_field_available=sum(r["original_available"] for r in clauses),
            donor_field_available=sum(r["exchanged_available"] for r in clauses),
        ),
        arms=arms,
        paired=pairs,
        criteria=gates,
        qualified=all(gates.values()),
        bootstrap=dict(draws=10000, seed=20261204),
        field_changes={
            arm: {
                k: sum(r[arm + "_changes"][k] for r in clauses)
                for k in ("output", "program", "spelling", "division")
            }
            for arm in ("exchanged", "slot_swap", "lemma_only")
        },
        distinct_train_notes=len(refs.train_notes),
    )


def examples(stage, cases, clauses, pixels, refs, directory):
    idx = {}
    palette = data.load_palette()
    with ZipFile(directory / "pixels.zip") as originals, ZipFile(
        stage / "specimens.zip", "w"
    ) as z:
        for c, r in zip(cases, clauses, strict=True):
            a = r["arms"]
            for name, when in (
                ("first_gain", a["learned"]["exact"] and not a["prior"]["exact"]),
                ("first_loss", a["prior"]["exact"] and not a["learned"]["exact"]),
                ("first_exchange_change", r["exchanged_changes"]["output"]),
                ("first_novel_exact", a["learned"]["novel"] and a["learned"]["exact"]),
                (
                    "first_verbatim_exact",
                    not a["learned"]["novel"] and a["learned"]["exact"],
                ),
            ):
                if not when or name in idx:
                    continue
                ex = dict(
                    id=r["id"],
                    headword=r["headword"],
                    novel=a["learned"]["novel"],
                    images={},
                    transcriptions={},
                )

                def add(k, b, text):
                    member = f"{name}/{k}.png"
                    z.writestr(ZipInfo(member), b)
                    ex["images"][k] = dict(member=member, sha256=sha256(b).hexdigest())
                    ex["transcriptions"][k] = text

                imgs = {k: c[k] for k in ("source", "field", "exchanged_field")} | {
                    arm: v["png"] for arm, v in c["arms"].items()
                }
                for k, digest in imgs.items():
                    add(k, originals.read(digest + ".png"), refs.text(pixels[digest]))
                for i, (_, seq, text) in enumerate(refs.linked[r["id"]]):
                    add(
                        f"reference_{i}",
                        panel.png_bytes(raster.pack_note(seq, palette)),
                        text,
                    )
                idx[name] = ex
    return idx


def run(expected):
    cases, pixels = verified(WORK, expected)
    # No previous operation in this process opens the DEV reference store or parses its note suffix.
    refs = references()
    packet = panel.mask(cases, pixels, refs, WORK, expected)
    clauses, links = evaluate(cases, pixels, refs)
    report = summary(cases, clauses, links, refs)
    report.update(
        freeze=expected,
        dev_references_sha256=data.hashfile(data._bound("dev.references.jsonl.gz")),
        panel_sha256=packet,
        verified_pngs=len(pixels),
        verified_answers=len(cases) * len(ARMS),
        readback_aliases={
            k: v
            for k, v in refs.labels.items()
            if len(v) > 1 and any(k in s for s in pixels.values())
        },
    )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PUBLIC) as tmp:
        stage = Path(tmp)
        report["specimens"] = examples(stage, cases, clauses, pixels, refs, WORK)
        for name, rows in [("clause_scores", clauses), ("note_scores", links)]:
            data.write_gzip(stage / (name + ".jsonl.gz"), map(data.line, rows))
        report["files"] = {p.name: data.hashfile(p) for p in stage.iterdir()}
        panel.write(stage / "score.json", report)
        for f in stage.iterdir():
            out = PUBLIC / f.name
            if out.exists():
                bound(out, data.hashfile(f))
            else:
                f.rename(out)
    print(
        json.dumps(
            dict(
                denominators=report["denominators"],
                exact={k: v["exact"]["all"] for k, v in report["arms"].items()},
                criteria=report["criteria"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    run(parser.parse_args().freeze_sha256)
