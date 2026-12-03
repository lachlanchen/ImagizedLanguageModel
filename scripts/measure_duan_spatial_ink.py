"""Fit a physical escape distribution and replay the released Duan test notes."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ilm.spatial_ink import PIXELS, SpatialInk
from ilm.visual_lm.duan_writer import ESCAPE
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_glyph import MODEL, restore

ROOT = data.ROOT
OLD = ROOT / "references/evidence/duan_glyph_writer"
PUBLIC = ROOT / "references/evidence/duan_spatial_ink"
STATE = ROOT / "models/duan_spatial_ink"
PROTOCOL = ROOT / "references/duan_spatial_ink_protocol.md"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    if PUBLIC.exists():
        raise FileExistsError(f"Completed evaluation at {PUBLIC}")
    score_file, freeze_file = OLD / "score.json", OLD / "freeze.json"
    score = json.loads(score_file.read_bytes())
    freeze = json.loads(freeze_file.read_bytes())
    if (
        data.hashfile(score_file)
        != "9bfd6bad9b503c961015793ab98b250f0d1cdb1d4432863e704f64de6cd856bd"
        or data.hashfile(freeze_file) != score["freeze_sha256"]
        or data.hashfile(MODEL) != freeze["model_sha256"]
    ):
        raise ValueError("Prior model or evaluation binding differs")
    previous = restore(MODEL)
    weights = previous.tables[()]
    start = monotonic()
    model = SpatialInk.fit(
        ((raw, weights[previous.index[k]]) for k, raw in previous.palette.items()),
        np.exp2(previous.log_intensity),
    )
    fit_seconds = monotonic() - start
    excluded = math.fsum(2 ** model.log_mass(raw) for raw in previous.palette.values())
    blank = 2 ** model.log_mass(bytes(PIXELS))
    z = 1 - math.fsum((blank, excluded))
    if not 0 < z <= 1:
        raise ValueError("Degenerate conditional distribution")
    bound = ESCAPE * 2 ** model.first_ink_log_bound() / z
    guaranteed = (1 - ESCAPE) / (len(previous.keys) + 1)
    with TemporaryDirectory(dir=PUBLIC.parent) as directory:
        stage = Path(directory)
        release = stage / "evidence"
        release.mkdir()
        state = stage / "frequencies.npz"
        np.savez_compressed(state, frequencies=model.frequencies)
        with np.load(state, allow_pickle=False) as restored:
            coded = SpatialInk(restored["frequencies"])
        # Only the frozen training state participated in the fit above.
        gold = {n["id"]: n["query"] for e in data.load("test") for n in e["notes"]}
        palette = data.load_palette()
        if set(gold) != {n["id"] for n in score["notes"]} or len(gold) != len(
            score["notes"]
        ):
            raise ValueError("Reference-note roster mismatch")
        counts = Counter()
        for row in score["notes"]:
            novel = [k for k in gold[row["id"]] if k not in previous.index]
            counts.update(novel)
            old_bits = math.fsum(previous.unseen_bits(palette[k]) for k in novel)
            for arm in row["arms"].values():
                if len(novel) != arm["counts"].get("unseen", 0) or not math.isclose(
                    old_bits, arm["bits"].get("unseen", 0), rel_tol=1e-11, abs_tol=1e-10
                ):
                    raise ValueError(f"Original unseen cost differs for {row['id']}")
        ledger = []
        offset = 0
        with (release / "tiles.bin").open("wb") as stream:
            for key, occurrences in sorted(counts.items()):
                raw = palette[key]
                wire = coded.encode(raw)
                decoded = coded.decode(wire)
                if decoded != raw or sha256(decoded).hexdigest() != key:
                    raise ValueError("Unseen tile did not round trip")
                pixel_bits = -coded.log_mass(raw)
                ledger.append(
                    dict(
                        tile=key,
                        occurrences=occurrences,
                        frame_bytes=len(wire),
                        offset=offset,
                        iid_escape_bits=previous.unseen_bits(raw),
                        spatial_raw_bits=pixel_bits,
                        spatial_escape_bits=-math.log2(ESCAPE)
                        + pixel_bits
                        + math.log2(z),
                    )
                )
                stream.write(wire)
                offset += len(wire)
        data.write_gzip(release / "tiles.jsonl.gz", map(data.line, ledger))
        n = counts.total()
        old = math.fsum(r["occurrences"] * r["iid_escape_bits"] for r in ledger)
        new = math.fsum(r["occurrences"] * r["spatial_escape_bits"] for r in ledger)
        arms = {}
        for arm, r in score["arms"].items():
            original = r["likelihood"]
            if original["groups"]["unseen"]["events"] != n:
                raise ValueError("Incomplete unseen events")
            arms[arm] = dict(
                events=original["events"],
                old_bpe=original["bits_per_event"],
                new_bpe=(original["bits"] - old + new) / original["events"],
            )
        result = dict(
            old_score_sha256=data.hashfile(score_file),
            old_freeze_sha256=data.hashfile(freeze_file),
            protocol_sha256=data.hashfile(PROTOCOL),
            byte_model_sha256=data.hashfile(state),
            source_sha256={
                str(p.relative_to(ROOT)): data.hashfile(p)
                for p in (Path(__file__).resolve(), ROOT / "ilm/spatial_ink.py")
            },
            training_glyphs=len(previous.keys),
            training_ink_events=sum(weights[previous.index[k]] for k in previous.keys),
            fit_seconds=fit_seconds,
            stored_model_bytes=state.stat().st_size,
            excluded_blank_mass=blank,
            excluded_seen_mass=excluded,
            remaining_mass=z,
            unseen_probability_upper_bound=bound,
            best_seen_or_eos_lower_bound=guaranteed,
            greedy_unchanged_certificate=bound < guaranteed,
            distinct_unseen=len(ledger),
            unseen_occurrences=n,
            old_unseen_bpg=old / n,
            new_unseen_bpg=new / n,
            unseen_fraction_saved=1 - new / old,
            raw_distinct_ideal_bits=sum(r["spatial_raw_bits"] for r in ledger),
            distinct_wire_bytes=offset,
            distinct_wire_sha256=data.hashfile(release / "tiles.bin"),
            ledger_sha256=data.hashfile(release / "tiles.jsonl.gz"),
            arms=arms,
            passes_physical_criteria=new <= 0.9 * old,
        )
        save(release / "result.json", result)
        STATE.mkdir(parents=True, exist_ok=True)
        dest = STATE / state.name
        if dest.exists() and data.hashfile(dest) != result["byte_model_sha256"]:
            raise ValueError("Incompatible prior state")
        state.replace(dest)
        release.rename(PUBLIC)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
