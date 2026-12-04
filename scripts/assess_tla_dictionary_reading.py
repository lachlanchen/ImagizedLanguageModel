"""Join a jointly frozen dictionary-reader release to the earlier edition labels."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
EVIDENCE = ROOT / "references/evidence"
NEW = EVIDENCE / "tla_dictionary_reading"
OLD = EVIDENCE / "tla_open_form_reading"
OLD_PIN = "fc389dc2794ae7b5c43eab3d8b4748dfc2c0e6e3ffe05d2f87ee96cbd4e9cab6"
GRADE = EVIDENCE / "tla_open_form_assessment/scores.jsonl.gz"
GRADE_PIN = "8052dae489653175e015fac13c7bbea9f0be90f6d8e8f932372f8ea612f3f473"
MODEL = ROOT / "models/tla_dictionary_reader"
OUT = EVIDENCE / "tla_dictionary_reading_assessment"
ARMS = ("baseline", "full", "exact", "shuffled")
SPLITS = ("dev", "test")
ADDRESS = ("id", "position", "word", "start", "end", "form_sha256", "focal_png")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sealed(root, expected):
    require(native.file_hash(root / "freeze.json") == expected, "Wrong external seal")
    receipt = json.loads((root / "freeze.json").read_bytes())
    for n, h in receipt["bindings"].items():
        require(native.file_hash(ROOT / n) == h, f"Binding mismatch: {n}")
    for n, h in receipt["files"].items():
        require(native.file_hash(root / n) == h, f"File mismatch: {n}")
    require(
        {"dev.emissions.jsonl.gz", "test.emissions.jsonl.gz", "pixels.zip"}
        <= receipt["files"].keys(),
        "Incomplete joint release",
    )
    return receipt


def read_dictionary(receipt):
    require(
        "models/tla_dictionary_reader/fit.json" in receipt["bindings"],
        "Unbound dictionary",
    )
    fit = json.loads((MODEL / "fit.json").read_bytes())
    for n, h in fit["files"].items():
        require(native.file_hash(MODEL / n) == h, "Changed dictionary: " + n)
    with gzip.open(MODEL / "dictionary.json.gz", "rb") as f:
        grouped = defaultdict(list)
        for item in json.load(f):
            grouped[tuple(item["keys"])].append(item["entry"])
    forms = sorted(grouped)
    buffer = gzip.decompress((MODEL / "tiles.bin.gz").read_bytes())
    palette = {
        native.H(buf): buf
        for i in range(0, len(buffer), 1024)
        for buf in [buffer[i : i + 1024]]
    }
    require(all(len(tile) == 1024 for tile in palette.values()), "Partial tile")
    ids = {entry["lemma_id"] for entries in grouped.values() for entry in entries}
    order = sorted(
        ids,
        key=lambda lid: (
            native.H(native.dump(["tla-dictionary-permutation-v1", lid])),
            lid,
        ),
    )
    perm = dict(zip(order, order[1:] + order[:1], strict=True))
    return forms, grouped, palette, perm


def authenticate_words(oldzip, newzip, forms, grouped, perm):
    words = []
    images = {}
    for split in SPLITS:
        name = split + ".emissions.jsonl.gz"
        for case, prior in zip(
            native.records(NEW / name), native.records(OLD / name), strict=True
        ):
            require(
                all(case[k] == prior[k] for k in ("id", "component", "source")),
                "Source-order mismatch",
            )
            for word, old in zip(case["words"], prior["words"], strict=True):
                require(
                    all(word[k] == old[k] for k in ADDRESS), "Word address mismatch"
                )
                known = not old["oov"]
                rec = old["arms"]["nearest"]
                require(
                    word["baseline_record_sha256"] == native.H(native.dump(rec)),
                    "Nearest record changed",
                )
                base = rec["predicted"]["lemma_id"]
                td = 0 if known else rec["evidence"]["nearest"]["distance"]
                require(
                    (known, base, td)
                    == (word["known"], word["baseline"], word["train_distance"]),
                    "Nearest decision changed",
                )
                for sha in (case["source"], word["focal_png"]):
                    if sha not in images:
                        data = newzip.read(sha + ".png")
                        require(
                            native.H(data) == sha and data == oldzip.read(sha + ".png"),
                            "Changed original PNG",
                        )
                        images[sha] = data
                idx = word["witness_indices"]
                require(
                    idx == sorted(set(idx)) and all(0 <= i < len(forms) for i in idx),
                    "Bad witness indices",
                )
                labels = sorted(
                    {entry["lemma_id"] for i in idx for entry in grouped[forms[i]]}
                )
                dd = word["dictionary_distance"]
                require(
                    labels == word["tied_lemmas"] and len(idx) == word["tied_forms"],
                    "Bad witness labels",
                )
                require(
                    (dd is None and not idx) or (bool(idx) and 0 <= dd < td),
                    "Invalid dictionary distance",
                )
                if idx:
                    focal = native.read(images[word["focal_png"]])[0]
                    if dd == 0:
                        require(
                            len(idx) == 1 and forms[idx[0]] == focal,
                            "Exact dictionary form mismatch",
                        )
                    else:
                        from rapidfuzz.distance import Levenshtein

                        require(
                            all(
                                Levenshtein.distance(focal, forms[i]) == dd for i in idx
                            ),
                            "Witness distance mismatch",
                        )
                used = len(labels) == 1
                selected = labels[0] if used else base
                require(
                    (word["full"], word["exact"], word["shuffled"])
                    == (
                        selected,
                        selected if dd == 0 else base,
                        perm[selected] if used else base,
                    ),
                    "Interpolation or control mismatch",
                )
                record = {
                    k: word[k]
                    for k in (
                        *ADDRESS,
                        *ARMS,
                        "known",
                        "train_distance",
                        "dictionary_distance",
                        "tied_forms",
                        "tied_lemmas",
                        "witness_indices",
                        "baseline_record_sha256",
                    )
                }
                words.append(
                    dict(
                        split=split,
                        line_id=case["id"],
                        component=case["component"],
                        source=case["source"],
                        eligible=used,
                        **record,
                    )
                )
    return words, images


def paired(rows, arm, control):
    counts = Counter((r[arm] == r["gold"], r[control] == r["gold"]) for r in rows)
    return dict(
        both=counts[True, True],
        gains=counts[True, False],
        losses=counts[False, True],
        neither=counts[False, False],
    )


def describe(rows):
    return dict(
        n=len(rows),
        eligible=sum(r["eligible"] for r in rows),
        changed={arm: sum(r[arm] != r["baseline"] for r in rows) for arm in ARMS},
        correct={arm: sum(r[arm] == r["gold"] for r in rows) for arm in ARMS},
        full_vs={a: paired(rows, "full", a) for a in ARMS if a != "full"},
    )


def score(seal, destination):
    receipt = sealed(NEW, seal)
    sealed(OLD, OLD_PIN)
    forms, entries, palette, perm = read_dictionary(receipt)
    with ZipFile(NEW / "pixels.zip") as newzip, ZipFile(OLD / "pixels.zip") as oldzip:
        words, images = authenticate_words(oldzip, newzip, forms, entries, perm)
    require(native.file_hash(GRADE) == GRADE_PIN, "Changed earlier gold ledger")
    seen = set()
    for r, previous in zip(words, native.records(GRADE), strict=True):
        require(
            r["id"] not in seen
            and all(
                r[k] == previous[k]
                for k in (*ADDRESS, "source", "split", "component", "line_id")
            ),
            "Gold address mismatch",
        )
        seen.add(r["id"])
        require(
            r["baseline"] == previous["arms"]["nearest"]["predicted"]["lemma_id"],
            "Earlier score does not match",
        )
        r["gold"] = previous["gold"]["lemma_id"]
        require(r["gold"] is not None, "Missing edition label")
        r["gold_in_fit"] = previous["fit_lemma_count"] > 0
        r["gold_in_dictionary"] = r["gold"] in perm

    counts = {}
    members = {}
    specimens = {}
    for split, (expected_lines, expected_oov) in zip(
        SPLITS, ((253, 330), (269, 331)), strict=True
    ):
        rows = [r for r in words if r["split"] == split]
        oov = [r for r in rows if not r["known"]]
        known = [r for r in rows if r["known"]]
        line_count = len({r["line_id"] for r in rows})
        require(
            (line_count, len(oov)) == (expected_lines, expected_oov),
            "Wrong denominator",
        )

        def subset(fn):
            return describe([r for r in oov if fn(r)])

        counts[split] = dict(
            lines=line_count,
            all_positions=describe(rows),
            known=describe(known),
            unseen=describe(oov),
            eligible=subset(lambda r: r["eligible"]),
            closer_conflicting=subset(lambda r: r["tied_forms"] and not r["eligible"]),
            no_closer=subset(lambda r: not r["tied_forms"]),
            eligible_exact=subset(
                lambda r: r["eligible"] and r["dictionary_distance"] == 0
            ),
            eligible_positive=subset(
                lambda r: r["eligible"] and r["dictionary_distance"] > 0
            ),
            gold_outside_fit=subset(lambda r: not r["gold_in_fit"]),
            gold_outside_fit_in_dictionary=sum(
                not r["gold_in_fit"] and r["gold_in_dictionary"] for r in oov
            ),
        )
        specimens[split] = {}
        for role in ("gain", "loss"):
            picked = next(
                (
                    r
                    for r in oov
                    if (r["full"] == r["gold"], r["baseline"] == r["gold"])
                    == (role == "gain", role == "loss")
                ),
                None,
            )
            if picked is None:
                specimens[split][role] = None
                continue
            i = picked["witness_indices"][0]
            witness = native.pack((forms[i],), palette)
            specimen = dict(
                **picked,
                first_witness_index=i,
                witness_form_sha256=native.H(native.dump(forms[i])),
                witness_entries=entries[forms[i]],
                witness_png_sha256=native.H(witness),
            )
            specimens[split][role] = specimen
            prefix = f"{split}/first_{role}/"
            members.update(
                {
                    prefix + "source.png": images[picked["source"]],
                    prefix + "focal.png": images[picked["focal_png"]],
                    prefix + "dictionary.png": witness,
                    prefix + "case.json": native.dump(specimen) + b"\n",
                }
            )
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        root = Path(tmp)
        with (root / "scores.jsonl.gz").open("wb") as fp, gzip.GzipFile(
            filename="", fileobj=fp, mode="wb", mtime=0
        ) as gz:
            for r in words:
                gz.write(native.dump(r) + b"\n")
        with ZipFile(root / "specimens.zip", "w") as z:
            for name, b in members.items():
                z.writestr(ZipInfo(name), b)
        (root / "specimens.json").write_bytes(native.dump(specimens) + b"\n")
        result = dict(
            freeze_sha256=seal,
            prior_freeze_sha256=OLD_PIN,
            gold_sha256=GRADE_PIN,
            audit_sha256=native.file_hash(__file__),
            splits=counts,
            files={p.name: native.file_hash(p) for p in sorted(root.iterdir())},
        )
        (root / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        for p in root.iterdir():
            require(
                not (destination / p.name).exists()
                or native.file_hash(p) == native.file_hash(destination / p.name),
                "Existing result differs",
            )
        for p in root.iterdir():
            p.replace(destination / p.name)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    score(args.freeze_sha256, args.output)
