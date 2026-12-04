"""Post-freeze optical exposure audit of new Egyptian sources and all authentic alternatives."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.freeze_tla_phrase_relay import NATIVE, PUBLIC as RELAY
from scripts.write_tla_glossary import immutable

BASE = data.PUBLIC.parent
HISTORY = {
    "tla_translation": "a25bc3794fd8f5c3b805c2267706f669fe1b634693a560978b47a071ce47e9fe",
    "tla_qwen_translation": "3d5ad42f2139c5e0856658c97e614c78bcf53e374d0825f01cb2c43963984ed0",
    "tla_lexical_cue_release": "53a80c6f9cad60e1b03eb787248e50f7165fe495a7a71258376c562958f9b38c",
    "tla_glossary_translation": "074ff5e6074349e98a032febe4a06bf38506a90da52adccc3ab97d20849fe2d0",
    "tla_glossary_relay": "9bf26af073e668ac42eb67beb81c43536eeb3e3a4f0f62014a7d9e545f800831",
}


def grid(raw):
    with Image.open(BytesIO(raw)) as im:
        return im.size, native.H(im.convert("L").tobytes())


def historical_outputs():
    books = {}
    for name, pin in HISTORY.items():
        root = BASE / name
        assert native.file_hash(root / "freeze.json") == pin
        seal = json.loads((root / "freeze.json").read_bytes())
        raw_png, paint, words = set(), set(), set()
        samples = unrenderable = 0
        single = name == "tla_qwen_translation"
        for prefix in ("",) if single else ("", "test_"):
            ledger = "responses.json" if single else prefix + "emissions.json"
            bank = prefix + "pixels.zip"
            for f in (ledger, bank):
                assert native.file_hash(root / f) == seal["files"][f], f
            with ZipFile(root / bank) as z:
                for row in json.loads((root / ledger).read_bytes())["cases"]:
                    for a in [row] if single else row["arms"].values():
                        png = z.read(a["png"] + ".png")
                        assert native.H(png) == a["png"]
                        raw_png.add(a["png"])
                        paint.add(grid(png))
                        samples += 1
                        if name in ("tla_translation", "tla_lexical_cue_release"):
                            words.add(native.read(png))
                        else:
                            try:
                                seq = (
                                    native.render_known(a["text"]) if a["text"] else ()
                                )
                            except ValueError:
                                unrenderable += 1
                            else:
                                words.add(seq)
        books[name] = dict(
            raw_png=raw_png,
            gray_grid=paint,
            native_words=words,
            samples=samples,
            unrenderable=unrenderable,
        )
    return books


def reference_populations(fit):
    populations = {
        "fit_12712": dict(
            source={f.source for f in fit}, german={f.target for f in fit}
        )
    }
    earlier = {"source": set(), "german": set()}
    for split in data.SPLITS:
        earlier["source"].update(q.source for q in native.inputs(split))
        for r in native.references(
            split,
            freeze_path=BASE / "tla_translation/freeze.json",
            freeze_sha256=HISTORY["tla_translation"],
        ):
            earlier["german"].update(r.alternatives)
    populations["original_128"] = earlier
    old = BASE / "tla_glossary_assessment/records.jsonl.gz"
    assert (
        native.file_hash(old)
        == "da9f18d8544d6c1fa4e6d1da60d2a685b3b31cafa96dc93e265d6acf9077d2ab"
    )
    originals = list(native.records(old))
    old_ids = {r["id"] for r in originals}
    assert len(old_ids) == 32
    populations["glossary_32"] = dict(
        source={
            q.source
            for s in data.SPLITS
            for q in data.upstream.inputs(s)
            if q.id in old_ids
        },
        german={
            native.render_known(e["text"]) for r in originals for e in r["references"]
        },
    )
    return populations


def audit(native_sha, relay_sha):
    auth = dict(
        freeze_path=NATIVE / "freeze.json",
        freeze_sha256=native_sha,
        relay_path=RELAY / "freeze.json",
        relay_sha256=relay_sha,
    )
    data.authenticate(**auth)
    fit = list(data.train())
    populations = reference_populations(fit)
    answers = historical_outputs()
    reports = {}
    for split in data.SPLITS:
        panel = {q.id for q in data.panel_inputs(split)}
        counts = defaultdict(Counter)
        displayed = defaultdict(lambda: defaultdict(Counter))
        genuine = defaultdict(lambda: defaultdict(Counter))
        for q, r in zip(
            data.inputs(split), data.references(split, **auth), strict=True
        ):
            assert q.id == r.id
            targets = {}
            for e in r.entries:
                seq = native.render_known(e["target_text"])
                assert seq == e["target"]
                targets.setdefault(seq, native.render_png(e["target_text"]))
            assert targets.keys() == set(r.alternatives)
            cohort = ["all", "panel"] if q.id in panel else ["all"]
            for subset in cohort:
                counts[subset].update(
                    dict(
                        sources=1,
                        distinct_target_links=len(targets),
                        original_target_rows=len(r.entries),
                    )
                )
            for side, surfaces in (("source", {q.source: q.png}), ("target", targets)):
                for seq, png in surfaces.items():
                    h = native.H(png)
                    painted = grid(png)
                    for subset in cohort:
                        for name, pool in populations.items():
                            original_side = "source" if side == "source" else "german"
                            genuine[subset][name][side + "_overlap"] += (
                                seq in pool[original_side]
                            )
                        for name, pool in answers.items():
                            c = displayed[subset][name]
                            c[side + "_raw_png"] += h in pool["raw_png"]
                            c[side + "_gray_grid"] += painted in pool["gray_grid"]
                            c[side + "_native_words"] += seq in pool["native_words"]
        reports[split] = dict(
            denominators=counts,
            earlier_reference_intersections=genuine,
            earlier_answer_intersections=displayed,
        )
    result = dict(
        native_sha256=native_sha,
        relay_sha256=relay_sha,
        preparation_sha256=native.file_hash(data.RECEIPT),
        code_sha256=native.file_hash(__file__),
        historical_freeze_sha256=HISTORY,
        previous_answers={
            k: dict(
                instances=v["samples"],
                distinct_pngs=len(v["raw_png"]),
                distinct_native_surfaces=len(v["native_words"]),
                qwen_strings_unrenderable_as_native=v["unrenderable"],
            )
            for k, v in answers.items()
        },
        splits=reports,
    )
    out = data.PUBLIC / "postfreeze_overlap.json"
    immutable(out, (json.dumps(result, indent=2) + "\n").encode())
    print(native.file_hash(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--relay-sha256", required=True)
    args = p.parse_args()
    audit(args.native_sha256, args.relay_sha256)
