"""Check whether frozen readings reconstruct the original four-row derivative page."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ilm import derivative_ink as ink
from ilm.derivative_base_sense import read_base_sense
from scripts.etym import affix_definition_data as data
from scripts.etym import printed_derivative_heads as printed
from scripts.etym.prepare_affix_definitions import WN, PINS

NATIVE = data.PUBLIC.with_name("printed_head_reading")
ASSESS = data.PUBLIC.with_name("printed_head_assessment")
OUT = data.PUBLIC.with_name("printed_head_pages")
RESERVATION = "5188d6fed66cbd934afb938bfac36b1805092fd3183d52657657b42e232d90ac"
ARMS = ("greedy", "beam", "pooled", "literal")
FIELDS = ("head", "base", "affix")


def json_bytes(obj):
    return (
        json.dumps(
            obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def product_page(prediction, protected, lookup):
    head, base, affix = (prediction[k] for k in FIELDS)
    if prediction["status"] == "abstain":
        data.check(base is None and affix is None, "Inconsistent abstention")
        return "abstain", None, None, None
    data.check(
        prediction["status"] == "ok" and all((head, base, affix)), "Incomplete analysis"
    )
    if base in protected:
        return "deferred_protected_base", None, None, None
    sense = lookup(base)
    if sense is None:
        return "no_renderable_first_sense", None, None, None
    gloss, address = sense
    return "rendered", ink.source(head, base, affix, gloss), address, gloss


def measure(native_sha, stage):
    source_path = printed.RECEIPT
    reserve_path = ASSESS / "reservation.json"
    observations_path = ASSESS / "observations.jsonl.gz"
    reservation = data.read(reserve_path, RESERVATION)
    expected = {
        source_path: printed.PREPARATION_SHA256,
        reserve_path: RESERVATION,
        observations_path: reservation["rows_sha256"],
    }
    native = data.validate_release(
        NATIVE, native_sha, {"emissions.jsonl.gz", "frame_weights.npz"}, expected
    )
    data.check(
        native["reservation_sha256"] == RESERVATION
        and native["preparation_sha256"]
        == reservation["preparation_sha256"]
        == printed.PREPARATION_SHA256,
        "Inconsistent native source cohort",
    )
    data.check(data.sha(WN) == PINS[WN], "Wrong WordNet edition")
    public = {(s, row["id"]): row for s in data.SPLITS for row in data.inputs(s)}
    protected = frozenset(row["head"] for row in public.values())
    data.check(len(public) == 1510, "Incomplete protection roster")
    observations = list(data.records(observations_path, reservation["rows_sha256"]))
    data.check(len(observations) == 209, "Wrong number of book observations")
    keys = list(dict.fromkeys(obs["source"] for obs in observations))
    em = list(
        data.records(
            NATIVE / "emissions.jsonl.gz", native["files"]["emissions.jsonl.gz"]
        )
    )
    data.check(keys == [r["id"] for r in em] and len(keys) == 206, "Changed crop order")
    data.check(
        all(r["source"] == r["id"] and set(r["arms"]) == set(ARMS) for r in em),
        "Incomplete frozen decisions",
    )
    predictions = {r["id"]: r["arms"] for r in em}
    queried = set()

    @lru_cache(maxsize=None)
    def lookup(base):
        data.check(base not in protected, "Protected lookup")
        queried.add(base)
        return read_base_sense(base)

    totals = {s: {arm: Counter() for arm in ARMS} for s in data.SPLITS}
    examples = {s: {arm: {} for arm in ARMS} for s in data.SPLITS}
    (stage / "examples").mkdir()
    ledger = []
    for i, obs in enumerate(observations):
        split, sid, crop = obs["split"], obs["id"], obs["source"]
        row = public[split, sid]
        data.check(
            (row["head"], row["group"]) == (obs["head"], obs["group"]),
            "Source address mismatch",
        )
        original = ink.source(*(row[k] for k in ink.FIELDS))
        data.check(
            data.digest(original) == row["source"], "Original page does not reproduce"
        )
        item = {
            k: obs[k]
            for k in ("split", "id", "group", "ordinal", "book", "priority", "seen")
        }
        item.update(index=i, crop=crop, original_page=row["source"], arms={})
        for arm in ARMS:
            pred = predictions[crop][arm]
            fields = {k: pred[k] for k in FIELDS}
            data.check(
                data.digest(ink.answer(pred["head"])) == pred["canonical_head_png"],
                "Changed returned spelling",
            )
            status, out, addr, gloss = product_page(pred, protected, lookup)
            flags = {k: fields[k] == row[k] for k in FIELDS}
            same = out == original if out is not None else None
            gloss_equal = None if gloss is None else gloss == row["base_gloss"]
            if out is not None:
                data.check(
                    same == (all(flags.values()) and gloss_equal),
                    "PNG/field discrepancy",
                )
                if flags["base"]:
                    data.check(
                        addr == row["base_address"] and gloss_equal,
                        "Base sense/address mismatch",
                    )
            info = dict(
                **fields,
                status=status,
                returned_status=pred["status"],
                matches=flags,
                base_sense=addr,
                base_gloss_equal=gloss_equal,
                base_gloss_sha256=None
                if gloss is None
                else data.digest(gloss.encode()),
                page=None if out is None else data.digest(out),
                exact=same,
            )
            item["arms"][arm] = info
            count = totals[split][arm]
            count["observations"] += 1
            count[status] += 1
            count["all_three_fields_exact"] += all(flags.values())
            if same is not None:
                count["exact" if same else "incorrect_page"] += 1
                outcome = "correct" if same else "incorrect"
                if outcome not in examples[split][arm]:
                    dest = stage / "examples" / (info["page"] + ".png")
                    dest.write_bytes(out)
                    examples[split][arm][outcome] = dict(
                        index=i,
                        id=sid,
                        book=obs["book"],
                        crop=crop,
                        original_page=row["source"],
                        output=str(dest.relative_to(stage)),
                        png=info["page"],
                    )
        ledger.append(item)
    data.check(not queried & protected, "Protected base accessed")
    rows_path = stage / "rows.jsonl.gz"
    rows_path.write_bytes(gzip.compress(b"".join(map(json_bytes, ledger)), mtime=0))
    files = {
        str(p.relative_to(stage)): data.sha(p)
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    }
    bindings = [
        NATIVE / "freeze.json",
        reserve_path,
        observations_path,
        source_path,
        data.RECEIPT,
        *(data.PUBLIC / (s + ".sources.jsonl.gz") for s in data.SPLITS),
        NATIVE / "emissions.jsonl.gz",
        Path(__file__).resolve(),
        data.ROOT / "ilm/derivative_ink.py",
        data.ROOT / "ilm/derivative_base_sense.py",
        data.ROOT / "scripts/etym/prepare_affix_definitions.py",
        data.PUBLIC / "WORDNET-LICENSE.txt",
    ]
    result = dict(
        bindings={str(p.relative_to(data.ROOT)): data.sha(p) for p in bindings},
        files=files,
        native_sha256=native_sha,
        wordnet_sha256=PINS[WN],
        split_counts=totals,
        examples=examples,
        observations=len(ledger),
        decisions=len(ledger) * len(ARMS),
        unique_crops=len(keys),
        protected_head_spellings=len(protected),
        safe_unique_base_queries=len(queried),
        protected_queries=0,
        lookup_words_sha256=data.digest(json_bytes(sorted(queried))),
        example_order="First safe rendered correct and incorrect in reserved book observation order, per split and arm.",
        comparison="Exact original four-field PNG bytes from public derivative inputs. Non-rendered outcomes retain null page and exactness.",
    )
    (stage / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha", required=True)
    a = p.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as td:
        stage = Path(td) / "release"
        stage.mkdir()
        measure(a.native_sha, stage)
        stage.rename(OUT)
    print(data.sha(OUT / "result.json"))


if __name__ == "__main__":
    main()
