"""Independent scalar scoring of the trained physical escape law on frozen states."""

import argparse
from collections import Counter
import gzip
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_usage_data as data
from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as old_data
from scripts.recount_shuowen_context_loss import Counts, MODES, TAIL

OLD = data.PUBLIC.with_name("shuowen_context_reading")
OLD_PIN = "6f81ace255cc2816d432b3b8028d2a4fb7d9c9a5aae14f94851f55f1aba10b45"
NATIVE = OLD.with_name("shuowen_physical_escape")
OUT = OLD.with_name("shuowen_physical_escape_score")
MODEL = codh.ROOT / "models/shuowen_physical_escape"
PANEL = OLD.with_name("shuowen_context_assessment")
SIGNED_PAIRS = "57620334a3dfd88245639b27724254ea4130098fb46c024930ca1a7f9ebe7442"
check = codh.check


def recurrent(tile):
    """Horizontal physical scan, with the MED implemented as a three-value median."""
    check(len(tile) == 1024, "Expected 1024 ink bytes")
    for i in range(1, len(tile)):
        row, col = divmod(i, 32)
        a = tile[i - 1] if col else 0
        b = tile[i - 32] if row else 0
        c = tile[i - 33] if row and col else 0
        pred = sorted((a, b, a + b - c))[1]
        ctx = ((((row // 8) * 4 + col // 8) * 4 + a // 64) * 4 + b // 64) * 4 + min(
            3, abs(a - b) // 32
        )
        yield ctx, (tile[i] - pred) % 256


class Residuals:
    def __init__(self, ink):
        multiplicity = Counter(
            ink.keys[c] for r in old_data.train() for c in r["gloss"][:-1]
        )
        # Integer replay counts; no parameter optimization or scored-model call.
        local = [0] * (1024 * 256)
        for k, count in multiplicity.items():
            for ctx, res in recurrent(ink.palette[k]):
                local[ctx * 256 + res] += count
        self.local = np.array(local, dtype=np.int64).reshape(1024, 256)
        self.global_counts = self.local.sum(axis=0)
        self.cells = sum(multiplicity.values())
        total = int(self.global_counts.sum())
        check(total == 1023 * self.cells, "Training residual population differs")
        global_prob = (self.global_counts + 0.5) / (total + 128)
        self.bits = -np.log2(
            (self.local + 16 * global_prob)
            / (self.local.sum(axis=1, keepdims=True) + 16)
        )
        self.cache = {}
        self.seen = {}

    def image_bits(self, tile):
        k = codh.digest(tile)
        if k not in self.cache:
            self.cache[k] = math.fsum(
                [8.0, *(self.bits[c, r] for c, r in recurrent(tile))]
            )
            self.seen[k] = tile
        else:
            check(self.seen[k] == tile, "Tile address collision")
        return self.cache[k]


def unpack(blob):
    with Image.open(BytesIO(blob)) as img:
        check(
            img.mode == "L" and img.height == 32 and img.width % 32 == 0,
            "Non-native target",
        )
        return [
            img.crop((x, 0, x + 32, 32)).tobytes().translate(data.INVERT)
            for x in range(0, img.width, 32)
        ]


def bits_for(state, tiles, counts, pixels):
    n = len(tiles)
    length = -math.log2(
        (counts.lengths[n] + 2.0**-n) / (sum(counts.lengths.values()) + 1)
    )
    old = []
    new = []
    tail = []
    for j, tile in enumerate(tiles):
        p = counts.empirical(
            codh.digest(tile),
            min(j, 3),
            state["q"],
            state["context_keys"],
            state["mode"],
        )
        empirical = math.log2(p) + math.log2(1023.0 / 1024) if p else -math.inf
        old.append(float(-np.logaddexp2(empirical, -TAIL)))
        new.append(float(-np.logaddexp2(empirical, -10.0 - pixels.image_bits(tile))))
        tail.append(p == 0.0)
    return dict(
        old=math.fsum([length, *old]),
        new=math.fsum([length, *new]),
        length_bits=length,
        old_cell=old,
        new_cell=new,
        tail=tail,
    )


def verify_release(pin):
    required = {
        s + "." + k
        for s in ("dev", "test")
        for k in ("pixels.zip", "emissions.jsonl.gz")
    } | {"cost.json"}
    rec = old_data.verify_release(
        NATIVE / "freeze.json", pin, required, [MODEL / "fit.json", OLD / "freeze.json"]
    )
    check(
        rec["counts"] == {"dev": 40, "test": 41}
        and codh.file_hash(OLD / "freeze.json") == OLD_PIN,
        "Wrong cohorts",
    )
    data.verify_native(OLD_PIN)
    combined = {}
    for s in ("dev", "test"):
        prev = old_data.read_jsonl(OLD / (s + ".emissions.jsonl.gz"))
        new = old_data.read_jsonl(NATIVE / (s + ".emissions.jsonl.gz"))
        comparisons = {}
        with ZipFile(NATIVE / (s + ".pixels.zip")) as z, ZipFile(
            OLD / (s + ".pixels.zip")
        ) as oldz:
            check(len(set(z.namelist())) == len(z.namelist()), "Repeated image")
            for name in z.namelist():
                check(
                    codh.digest(z.read(name)) == name.rsplit(".", 1)[0],
                    "Different image bytes",
                )
            for a, b in zip(prev, new, strict=True):
                check(
                    {k: v for k, v in a.items() if k != "arms"}
                    == {k: v for k, v in b.items() if k != "arms"}
                    and set(b["arms"]) == set(MODES),
                    "Different input or mode",
                )
                for k, ext in (
                    ("source", "jpg"),
                    ("context", "png"),
                    ("donor_context", "png"),
                ):
                    check(
                        z.read(a[k] + "." + ext) == oldz.read(a[k] + "." + ext),
                        "Different source bytes",
                    )
                cc = {}
                for m in MODES:
                    x, y = a["arms"][m], b["arms"][m]
                    state_blob = json.dumps(
                        x["state"],
                        separators=(",", ":"),
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode()
                    check(
                        codh.digest(state_blob) == y["state_sha256"]
                        and x["bits"] == y["original_bits"]
                        and x["png"] == y["original_png"],
                        "Detached source state or baseline output",
                    )
                    first = oldz.read(x["png"] + ".png")
                    second = z.read(y["png"] + ".png")
                    check(
                        first == z.read(x["png"] + ".png"),
                        "Original free PNG copy differs",
                    )
                    unchanged = first == second and all(
                        x[k] == y[k] for k in ("stop", "gloss", "body_keys")
                    )
                    check(unchanged == y["identical_output"], "Wrong free parity flag")
                    cc[m] = dict(old=first, new=second, unchanged=unchanged)
                comparisons[a["id"]] = cc
        combined[s] = (prev, new, comparisons)
    return rec, combined


def decision(costs):
    margin = math.fsum((costs[1], costs[2], -costs[0], -costs[3]))
    return dict(
        margin=margin, credit=0.5 if abs(margin) <= 1e-10 else float(margin > 0)
    )


def study_split(s, packed, refs, pairs, old_matrices, counts, image, ink):
    prev, new, comp = packed
    refs = {r["id"]: r for r in refs}
    bodies = {k: unpack(r["target_png_bytes"])[:-1] for k, r in refs.items()}
    output = []
    states = {}
    for a, b in zip(prev, new, strict=True):
        rid = a["id"]
        r = refs[rid]
        tiles = bodies[rid]
        check([codh.digest(t) for t in tiles] == r["body_keys"], "Unaddressed target")
        states[rid] = {m: a["arms"][m]["state"] for m in MODES}
        row = dict(
            id=rid,
            group=a["group"],
            ordinal=a["ordinal"],
            split=s,
            target_png=r["target_png"],
            image_bits=[image.image_bits(t) for t in tiles],
            modes={},
        )
        for m in MODES:
            x, y = a["arms"][m], b["arms"][m]
            state = states[rid][m]
            score = bits_for(state, tiles, counts, image)
            same = comp[rid][m]["unchanged"]
            originals = unpack(comp[rid][m]["old"])
            current = unpack(comp[rid][m]["new"])
            for arr, arm in ((originals, x), (current, y)):
                check(
                    [codh.digest(t) for t in arr]
                    == arm["body_keys"] + [ink.keys["也"]],
                    "Detached free tiles",
                )
            before = bits_for(state, originals[:-1], counts, image)
            after = before if same else bits_for(state, current[:-1], counts, image)
            check(
                abs(before["old"] - x["bits"]) < 1e-8
                and abs(after["new"] - y["bits"]) < 1e-8,
                "Returned free score differs",
            )
            row["modes"][m] = score | dict(
                identical=same,
                old_stop=x["stop"],
                new_stop=y["stop"],
                old_png=x["png"],
                new_png=y["png"],
                old_free_bits=before["old"],
                new_free_bits=after["new"],
                original_answer_new_loss=before["new"],
                new_answer_old_loss=after["old"],
                physical=y["png"] == r["target_png"],
                literal=y["gloss"] == r["gloss"],
            )
        output.append(row)
    paired = []
    for pair in pairs:
        stamp = dict(split=s, ids=pair, modes={})
        for m in MODES:
            costs = [
                bits_for(states[sid][m], bodies[target], counts, image)
                for sid in pair
                for target in pair
            ]
            old = [v["old"] for v in costs]
            new = [v["new"] for v in costs]
            orig = old_matrices[s, tuple(pair)]
            check(
                all(
                    abs(v - u) < 1e-8
                    for v, u in zip(old, orig["costs"][m], strict=True)
                )
                and decision(old)["credit"] == orig["decisions"][m],
                "Original pair replay differs",
            )
            stamp["modes"][m] = dict(
                old_cost=old, new_cost=new, old=decision(old), new=decision(new)
            )
        paired.append(stamp)
    return output, paired


def ci(vals):
    x = np.asarray(vals)
    draws = np.random.Generator(np.random.PCG64(20261223)).integers(
        len(x), size=(10000, len(x))
    )
    return dict(
        mean=float(x.mean()),
        limits=np.percentile(x[draws].mean(axis=1), [2.5, 97.5]).tolist(),
    )


def summarize(rows, pairs):
    ordered = sorted(rows, key=lambda r: r["group"])
    result = {}
    for m in MODES:
        observations = [r["modes"][m] for r in ordered]

        def total(k):
            return math.fsum(r[k] for r in observations)

        tails = [
            (u, v)
            for r in observations
            for u, v, t in zip(r["old_cell"], r["new_cell"], r["tail"])
            if t
        ]
        known = [
            (u, v)
            for r in observations
            for u, v, t in zip(r["old_cell"], r["new_cell"], r["tail"])
            if not t
        ]
        cells = len(tails) + len(known)
        matrix = [r["modes"][m] for r in pairs]
        result[m] = dict(
            families=len(rows),
            cells=cells,
            old_bits=total("old"),
            new_bits=total("new"),
            old_per_cell=total("old") / cells,
            new_per_cell=total("new") / cells,
            old_per_family=total("old") / len(rows),
            new_per_family=total("new") / len(rows),
            gain_per_family=ci([r["old"] - r["new"] for r in observations]),
            uniform_only_cells=len(tails),
            old_tail=math.fsum(x for x, y in tails),
            new_tail=math.fsum(y for x, y in tails),
            empirical_cells=len(known),
            old_supported=math.fsum(x for x, y in known),
            new_supported=math.fsum(y for x, y in known),
            length_bits=total("length_bits"),
            identical=sum(r["identical"] for r in observations),
            physical=sum(r["physical"] for r in observations),
            literal=sum(r["literal"] for r in observations),
            pairs=len(matrix),
            previous_decisions=dict(Counter(x["old"]["credit"] for x in matrix)),
            new_decisions=dict(Counter(x["new"]["credit"] for x in matrix)),
            changed_pair_decisions=sum(
                x["new"]["credit"] != x["old"]["credit"] for x in matrix
            ),
            max_margin_delta=max(
                abs(x["new"]["margin"] - x["old"]["margin"]) for x in matrix
            ),
        )
    return result


def measured_costs():
    fit = json.loads((MODEL / "fit.json").read_bytes())
    rec = {}
    for tag, root in (
        ("baseline_source_to_answer", OLD),
        ("physical_state_to_answer", NATIVE),
    ):
        timing = json.loads((root / "cost.json").read_bytes())
        all_calls = [
            v
            for arr in timing["cases_seconds"].values()
            for d in arr
            for v in d.values()
        ]
        rec[tag] = {k: v for k, v in timing.items() if k != "cases_seconds"} | dict(
            arm_calls=len(all_calls),
            warm_calls_seconds=math.fsum(all_calls),
            bytes=sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
            cost_sha256=codh.file_hash(root / "cost.json"),
        )
    return dict(
        physical_fit={k: v for k, v in fit.items() if k not in {"bindings", "files"}},
        physical_fit_bytes={k: (MODEL / k).stat().st_size for k in fit["files"]},
        release=rec,
    )


def dump_rows(path, records):
    path.write_bytes(
        gzip.compress(b"".join(codh.dump(r) + b"\n" for r in records), mtime=0)
    )


def main(pin):
    start = perf_counter()
    cpu_start = process_time()
    seal, outputs = verify_release(pin)
    ink = Ink.load(
        expected_sha256="dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae"
    )
    counts = Counts(ink)
    image = Residuals(ink)
    with np.load(MODEL / "prior.npz", allow_pickle=False) as state:
        check(
            np.array_equal(image.local, state["local_counts"])
            and np.array_equal(image.global_counts, state["global_counts"]),
            "Raw FIT residual histograms differ",
        )
        table = state["fitted_image_bits"]
        bank = sorted(counts.body_vocab)
        err = max(
            abs(image.image_bits(ink.palette[k]) - float(v))
            for k, v in zip(bank, table, strict=True)
        )
        check(err < 1e-8, "Fitted image bits differ")
    payload = MODEL / "prior.npz"
    check(
        str(payload.relative_to(codh.ROOT)) in seal["bindings"],
        "Missing physical prior binding",
    )
    reservation = PANEL / "reservation.json"
    codh.checked_file(
        reservation, "3bd23b70efda1ca920851125e733281cdc5913b514feb5d6ab8de466178ed38d"
    )
    roster = json.loads(reservation.read_bytes())
    codh.checked_file(PANEL / "pairs.jsonl.gz", SIGNED_PAIRS)
    matrices = {
        (r["split"], tuple(r["ids"])): r
        for r in old_data.read_jsonl(PANEL / "pairs.jsonl.gz")
        if r["kind"] == "primary"
    }
    rows = []
    pairs = []
    groups = {}
    prior_gold = OLD.with_name("shuowen_context_loss_recount") / "rows.jsonl.gz"
    codh.checked_file(
        prior_gold, "085e4453f24fed54ae3fce61d0de19bc6870281b16dbc852d19016f94f76b8df"
    )
    old_gold = {r["id"]: r for r in old_data.read_jsonl(prior_gold)}
    true_tiles = set()
    for s, packed in outputs.items():
        ref = list(data.references(s, OLD_PIN))
        true_tiles.update(k for r in ref for k in r["body_keys"])
        block, p = study_split(
            s, packed, ref, roster["pairs"][s], matrices, counts, image, ink
        )
        for r in block:
            for mode in MODES:
                check(
                    abs(
                        old_gold[r["id"]]["states"][mode]["bits"]
                        - r["modes"][mode]["old"]
                    )
                    < 1e-8,
                    "Original truly attached loss differs",
                )
        rows.extend(block)
        pairs.extend(p)
        groups[s] = summarize(block, p)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        d = Path(tmp) / OUT.name
        d.mkdir()
        dump_rows(d / "rows.jsonl.gz", rows)
        dump_rows(d / "pairs.jsonl.gz", pairs)
        tiles = [
            {
                "key": k,
                "image_bits": image.cache[k],
                "empirical_vocabulary": k in counts.body_vocab,
            }
            for k in sorted(true_tiles)
        ]
        dump_rows(d / "target_tiles.jsonl.gz", tiles)
        cg = Path("/sys/fs/cgroup") / Path(
            "/proc/self/cgroup"
        ).read_text().strip().split("::")[-1].lstrip("/")
        rec = dict(
            native_sha256=pin,
            original_sha256=OLD_PIN,
            prior_sha256=codh.file_hash(payload),
            script_sha256=codh.file_hash(Path(__file__)),
            basis_sha256=codh.file_hash(
                Path(__file__).with_name("recount_shuowen_context_loss.py")
            ),
            old_pairs_sha256=SIGNED_PAIRS,
            old_loss_ledger_sha256=codh.file_hash(prior_gold),
            files={f.name: codh.file_hash(f) for f in d.iterdir()},
            split=groups,
            target_types=len(tiles),
            fitted_tile_types=len(bank),
            fitted_cell_occurrences=image.cells,
            weighted_residuals=int(image.global_counts.sum()),
            maximum_fitted_tile_bits_difference=err,
            model_and_release_cost=measured_costs(),
            costs=dict(
                seconds=perf_counter() - start,
                cpu_seconds=process_time() - cpu_start,
                affinity=sorted(os.sched_getaffinity(0)),
                cgroup={
                    k: (cg / k).read_text().strip()
                    for k in (
                        "memory.max",
                        "memory.peak",
                        "memory.swap.max",
                        "memory.swap.peak",
                    )
                },
            ),
        )
        (d / "result.json").write_text(
            json.dumps(rec, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        d.rename(OUT)
    print(codh.file_hash(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    main(p.parse_args().freeze_sha256)
