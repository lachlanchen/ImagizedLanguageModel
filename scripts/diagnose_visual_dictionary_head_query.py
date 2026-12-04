"""Reference-assisted recall of TRAIN dictionary glosses for whole pictured usages."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from ilm.visual_lm import usage_writer as motor
from scripts import write_visual_usage as cli
from scripts.etym import visual_usage_lexicon as lex

ROOT = lex.ROOT
RELEASE = ROOT / "references/evidence/visual_dictionary_writer"
MODEL = ROOT / "models/visual_dictionary_writer"
OUT = ROOT / "references/evidence/visual_dictionary_head_query"
PROTO = ROOT / "references/visual_dictionary_head_query_protocol.md"
ARMS = ("broad", "repeated")
FREEZE = "0f921140b8cb3b6a255b011a8bedbc4bb55c0660063f8fd6cef27a6ca73d13d2"
COMPARISON = "56c4cc646f8eb1c4501f67b29b8bc8468a5e6ad81e9c7f91b19c22d4eae162ea"
EXPECTED_PROTOCOL = "732a780f76f8ec3913f5a3e415077522ce576452a77dc868804d74c6a17dacf7"


def bind():
    for path, expected in (
        (PROTO, EXPECTED_PROTOCOL),
        (RELEASE / "freeze.json", FREEZE),
        (MODEL / "comparison.json", COMPARISON),
    ):
        if lex.hashfile(path) != expected:
            raise ValueError(f"Changed release {path}")
    freeze = json.loads((RELEASE / "freeze.json").read_bytes())
    for base, collection in [(ROOT, "bindings"), (RELEASE, "files")]:
        for name, h in freeze[collection].items():
            if lex.hashfile(base / name) != h:
                raise ValueError(f"Changed binding {name}")


def sequence(raw):
    image = cli.open_png(raw)
    if image.mode == "L" and image.size == (1, 32) and image.getextrema() == (255, 255):
        return ()
    return motor.read_image(image)[0]


def fetch(z, key):
    raw = z.read(key + ".png")
    if sha256(raw).hexdigest() != key:
        raise ValueError("PNG address mismatch")
    return raw


def output(raw, stop, length, targets):
    keys = sequence(raw)
    if (
        len(keys) != length
        or length > motor.CAP
        or stop not in ("eos", "cap")
        or (stop == "cap" and length != motor.CAP)
        or (stop == "eos" and length >= motor.CAP)
    ):
        raise ValueError("Invalid native stop or ink length")
    return dict(
        png=sha256(raw).hexdigest(),
        stop=stop,
        length=length,
        hit=stop == "eos" and keys in targets,
    )


def put(z, name, raw):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    z.writestr(info, raw)


def counts(rows):
    results = {}
    for group in ("all", "old", "added"):
        cases = [r for r in rows if group == "all" or r["stratum"] == group]
        result = dict(
            usages=len(cases), distinct_heads=len({r["compound"] for r in cases})
        )
        for arm in ARMS:
            pair = Counter()
            for r in cases:
                orig, query = (r[arm][mode] for mode in ("original", "dictionary"))
                pair[
                    "both"
                    if orig["hit"] and query["hit"]
                    else "gain"
                    if query["hit"]
                    else "loss"
                    if orig["hit"]
                    else "neither"
                ] += 1
                pair["original_" + orig["stop"]] += 1
                pair["dictionary_" + query["stop"]] += 1
            result[arm] = {
                k: pair[k]
                for k in (
                    "both",
                    "gain",
                    "loss",
                    "neither",
                    "original_eos",
                    "original_cap",
                    "dictionary_eos",
                    "dictionary_cap",
                )
            }
        for mode in ("original", "dictionary"):
            outcomes = [
                (r["broad"][mode]["hit"], r["repeated"][mode]["hit"]) for r in cases
            ]
            result[mode + "_broad_vs_repeated"] = {
                k: outcomes.count(pair)
                for k, pair in (
                    ("both", (True, True)),
                    ("broad_only", (True, False)),
                    ("repeated_only", (False, True)),
                    ("neither", (False, False)),
                )
            }
        results[group] = result
    return results


def cohort(z):
    bank = lex.Lexicon().bank
    manifest = json.loads((RELEASE / "emissions.json").read_bytes())["cases"]
    rows, ids = [], set()
    for index, case in enumerate(manifest):
        if len(case["examples"]) != 2:
            raise ValueError("Unexpected number of queries")
        for j, ex in enumerate(case["examples"]):
            if ex["id"] in ids:
                raise ValueError("Repeated usage ID")
            ids.add(ex["id"])
            whole = sequence(fetch(z, ex["png"]))
            matches = bank.get(whole)
            if matches:
                rows.append(
                    (
                        dict(
                            head_index=index,
                            usage_index=j,
                            id=ex["id"],
                            head_id=case["id"],
                            head=case["head"],
                            compound=ex["png"],
                            stratum="old"
                            if any(k == "previous" for k, _ in matches)
                            else "added",
                        ),
                        ex["arms"],
                        matches,
                    )
                )
    if (len(manifest), len(ids), Counter(r["stratum"] for r, _, _ in rows)) != (
        204,
        408,
        {"old": 14, "added": 61},
    ):
        raise ValueError("Source-only census differs from registered cohort")
    return rows


def measure():
    bind()
    if OUT.exists():
        raise FileExistsError(f"Existing diagnostic {OUT}; use --verify")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    images, rows = {}, []
    keys, palette = lex.src._keys(), lex.src.palette()
    with ZipFile(RELEASE / "pixels.zip") as z:
        roster = cohort(z)
        writers = {a: cli.PageWriter(*motor.Writer.load(MODEL / a)) for a in ARMS}
        for row, arms, matches in roster:
            h, compound = fetch(z, row["head"]), fetch(z, row["compound"])
            images.update({row["head"]: h, row["compound"]: compound})
            row["headword_readings"] = sorted({r["head"] for _, r in matches})
            row["train_glosses"] = []
            targets = set()
            for origin, record in matches:
                tiles = lex.src.encode(record["gloss"], keys)
                raw = cli.png(lex.src.strip(tiles, palette))
                assert sequence(raw) == tiles
                key = sha256(raw).hexdigest()
                row["train_glosses"].append(
                    dict(
                        origin=origin, loc=record["loc"], gloss=record["gloss"], png=key
                    )
                )
                images[key] = raw
                targets.add(tiles)
            for arm, writer in writers.items():
                orig = arms[arm]
                raw = fetch(z, orig["png"])
                images[orig["png"]] = raw
                original = output(raw, orig["stop"], orig["length"], targets)
                # blind_free with the compound in the head field is DEFINE, compound, SEP.
                # The API also registers its second strip but its cells never enter that source.
                raw, stop, length = writer.generate(compound, compound, blind=True)
                query = output(raw, stop, length, targets)
                images[query["png"]] = raw
                row[arm] = dict(original=original, dictionary=query)
            rows.append(row)

    examples = {}
    for arm in ARMS:
        for name, condition in (
            ("first_gain", lambda o, q: q and not o),
            ("first_miss", lambda o, q: not q),
        ):
            examples[arm + "_" + name] = next(
                (
                    r["id"]
                    for r in rows
                    if condition(r[arm]["original"]["hit"], r[arm]["dictionary"]["hit"])
                ),
                None,
            )
    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        (stage / "rows.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        )
        with ZipFile(stage / "pixels.zip", "w") as z:
            for k, b in sorted(images.items()):
                put(z, k + ".png", b)
        with ZipFile(stage / "specimens.zip", "w") as z:
            for selected, uid in examples.items():
                if uid is None:
                    continue
                r = next(r for r in rows if r["id"] == uid)
                put(
                    z,
                    selected + "/case.json",
                    json.dumps(r, ensure_ascii=False, indent=2).encode(),
                )
                mapping = {"head": r["head"], "usage_as_head": r["compound"]}
                for arm in ARMS:
                    for mode in ("original", "dictionary"):
                        mapping[arm + "_" + mode] = r[arm][mode]["png"]
                for i, g in enumerate(r["train_glosses"]):
                    mapping[f"train_gloss_{i:02d}"] = g["png"]
                for n, k in mapping.items():
                    put(z, selected + "/" + n + ".png", images[k])
        result = dict(
            protocol_sha256=EXPECTED_PROTOCOL,
            freeze_sha256=FREEZE,
            comparison_sha256=COMPARISON,
            code_sha256=lex.hashfile(Path(__file__)),
            threads=1,
            torch_version=torch.__version__,
            counts=counts(rows),
            examples=examples,
            files={p.name: lex.hashfile(p) for p in stage.iterdir()},
        )
        (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(OUT)


def verify():
    bind()
    result = json.loads((OUT / "result.json").read_bytes())
    if any(lex.hashfile(OUT / n) != h for n, h in result["files"].items()):
        raise ValueError("Changed diagnostic files")
    rows = json.loads((OUT / "rows.json").read_bytes())
    with ZipFile(OUT / "pixels.zip") as z, ZipFile(RELEASE / "pixels.zip") as frozen:
        for row, (original, arms, matches) in zip(rows, cohort(frozen), strict=True):
            if any(row[k] != v for k, v in original.items()):
                raise ValueError("Source join differs")
            targets = {sequence(fetch(z, g["png"])) for g in row["train_glosses"]}
            keys = lex.src._keys()
            if targets != {lex.src.encode(r["gloss"], keys) for _, r in matches}:
                raise ValueError("TRAIN glosses differ")
            for arm in ARMS:
                original_arm = row[arm]["original"]
                if any(
                    original_arm[k] != arms[arm][k] for k in ("png", "stop", "length")
                ):
                    raise ValueError("Original frozen answer differs")
                for item in row[arm].values():
                    if (
                        output(
                            fetch(z, item["png"]), item["stop"], item["length"], targets
                        )
                        != item
                    ):
                        raise ValueError("Answer or credit differs")
    if result["counts"] != counts(rows):
        raise ValueError("Paired counts differ")
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify()
    else:
        measure()
