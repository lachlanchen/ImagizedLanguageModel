"""Localize writing errors along the authentic English glyph paths after source-only release."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from scripts.freeze_ordered_translation import (
    EVIDENCE,
    MODEL,
    OUT as RELEASE,
    ROOT,
    read,
)
from scripts.freeze_visual_usage import digest, save
from scripts.write_visual_usage import native

DEST = EVIDENCE / "ordered_translation_paths"
PROTOCOL = ROOT / "references/ordered_visual_translation_release_protocol.md"


def position_scores(gold, predicted, target):
    """Measure correct strict-margin preservation, omitting unrepresentable target labels."""
    g = np.asarray(gold, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    t = np.asarray(target)
    if g.shape != p.shape or len(g.shape) != 2 or len(t) != len(g) or g.shape[1] < 2:
        raise ValueError("Misaligned optical decisions")
    if (
        not np.isfinite(g).all()
        or not np.isfinite(p).all()
        or not np.issubdtype(t.dtype, np.integer)
    ):
        raise ValueError("Invalid native decision")
    ix = np.flatnonzero(t >= 0)
    if np.any(t[ix] >= g.shape[1]) or not np.all((t >= 0) | (t == -2)):
        raise ValueError("Invalid target label")
    options = g[ix].copy()
    options[np.arange(len(ix)), t[ix]] = -np.inf
    margin = g[ix, t[ix]] - options.max(axis=1)
    delta = p[ix] - g[ix]
    oscillation = np.ptp(delta, axis=1)
    certified = np.zeros(len(t), dtype=bool)
    certified[ix] = margin > oscillation
    correct_gold = np.argmax(g, axis=1) == t
    correct_pred = np.argmax(p, axis=1) == t
    if np.any(certified & ~(correct_gold & correct_pred)):
        raise ValueError("A certified choice disagreed with the actual logits")
    return certified, correct_gold, correct_pred, ix, margin, oscillation


def first_difference(left, right):
    for i, (l, r) in enumerate(zip(left, right)):
        if l != r:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


def read_cells(raw, length):
    if not length:
        return ()
    keys, _ = native(raw)
    if len(keys) != length:
        raise ValueError("Native image length disagrees with recorded trace")
    return tuple(keys)


def one_path(diag, keys, ordered_cells, stop, choices, free_blocks):
    mask = np.asarray(diag["valid"], dtype=bool)
    t = np.asarray(diag["target_indices"])[mask]
    key_to_id = {k: i for i, k in enumerate(choices) if i}
    expected = [key_to_id.get(key, -2) for key in keys] + [0]
    if list(t) != expected:
        raise ValueError(
            "Gold path differs from complete native reference including EOS"
        )
    full_gold = np.asarray(diag["logits"])[mask]
    full_gold_correct = int(np.sum(full_gold.argmax(axis=1) == t))
    # The published decoder has 192 drawn cells and one final EOS decision.
    n = min(len(t), 193)
    t = t[:n]
    g = full_gold[:n]
    p = np.asarray(diag["predicted_logits"])[mask][:n]
    if not np.array_equal(p, np.asarray(diag["local_gold_prefix_logits"])[mask][:n]):
        raise ValueError(
            "Within-block local history unexpectedly changes the joint motor"
        )
    cert, g_ok, p_ok, ix, margin, osc = position_scores(g, p, t)
    written = [key_to_id[k] for k in ordered_cells]
    if stop == "eos":
        written.append(0)
    visible_diff = first_difference(written, expected)
    frame = min(
        len(written),
        len(expected),
        (visible_diff + 1) if visible_diff is not None else len(expected),
    )
    replayed = bool(
        np.array_equal(
            p.argmax(axis=1)[:frame], np.asarray(written[:frame], dtype=np.int64)
        )
    )
    cap_decision = stop == "cap" and frame == 192
    if cap_decision:
        replayed = replayed and len(p) >= 193 and int(p[192].argmax()) != 0
    decision_count = (frame + int(cap_decision) + 3) // 4
    forced_states = np.asarray(diag["predicted_blocks"])[:decision_count]
    real_states = free_blocks[:decision_count]
    if forced_states.shape != real_states.shape:
        raise ValueError("Released and teacher-forced states disagree on path shape")
    drift = (
        float(np.max(np.abs(forced_states - real_states))) if decision_count else 0.0
    )
    g_first = next((int(i) for i in np.flatnonzero(~g_ok)), None)
    p_first = next((int(i) for i in np.flatnonzero(~p_ok)), None)
    censored = len(keys) > 192
    proved = bool(cert.all()) and not censored
    if proved and visible_diff is not None and replayed:
        raise ValueError("Fully certified visible path did not terminate correctly")
    row = dict(
        full_reference_events=len(expected),
        full_gold_correct=full_gold_correct,
        events=len(t),
        representable_events=len(ix),
        gold_correct=int(g_ok.sum()),
        predicted_correct=int(p_ok.sum()),
        certified=int(cert.sum()),
        gold_first_error=g_first,
        predicted_first_error=p_first,
        open_first_error=visible_diff,
        open_exact=visible_diff is None and stop == "eos",
        open_stop=stop,
        observed_prefix_matches=replayed,
        prefix_examined=frame,
        prefix_state_drift=drift,
        fully_certified=proved,
        cap_limited=censored,
        unknown=int((t == -2).sum()),
    )
    if visible_diff is None:
        failure = "all_correct"
    elif not replayed:
        failure = "replay_disagreement"
    elif cap_decision and visible_diff == 192:
        failure = "length_cap" if censored else "missed_end"
    elif visible_diff < len(t) and t[visible_diff] == -2:
        failure = "unknown_shape"
    elif visible_diff < len(t) and not g_ok[visible_diff]:
        failure = "gold_motor_error"
    else:
        failure = "predicted_state_error"
    row["first_failure"] = failure
    details = dict(
        target=t,
        representable_positions=ix,
        margin=margin,
        oscillation=osc,
        gold_choices=g.argmax(axis=1),
        predicted_choices=p.argmax(axis=1),
        latent_error=np.linalg.norm(
            np.asarray(diag["gold_blocks"], np.float64)[: (n + 3) // 4]
            - np.asarray(diag["predicted_blocks"], np.float64)[: (n + 3) // 4],
            axis=1,
        ),
    )
    return row, details


def summarize(rows):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "events",
            "full_reference_events",
            "full_gold_correct",
            "representable_events",
            "unknown",
            "gold_correct",
            "predicted_correct",
            "certified",
            "open_exact",
            "fully_certified",
            "observed_prefix_matches",
            "cap_limited",
        )
    }
    return dict(
        sources=len(rows),
        **counts,
        all_gold_correct=sum(
            r["full_gold_correct"] == r["full_reference_events"] for r in rows
        ),
        all_predicted_correct=sum(
            r["predicted_first_error"] is None and not r["cap_limited"] for r in rows
        ),
        max_prefix_state_drift=max(
            (r["prefix_state_drift"] for r in rows), default=None
        ),
        first_failure=dict(Counter(r["first_failure"] for r in rows)),
    )


@torch.inference_mode()
def run(seal):
    from ilm.visual_lm.ordered_block_translation import BlockTranslator
    from scripts.etym import fresh_translation_sources as corpus

    freeze_path = RELEASE / "freeze.json"
    if digest(freeze_path) != seal:
        raise ValueError("Unbound postfreeze join")
    receipt = read(freeze_path)
    for n, h in receipt["files"].items():
        if digest(RELEASE / n) != h:
            raise ValueError("Original release payload changed")
    for n, h in receipt["bindings"].items():
        if digest(ROOT / n) != h:
            raise ValueError("Original release binding changed")
    inputs = list(corpus.inputs())
    cases = read(RELEASE / "emissions.json")["cases"]
    runtime = BlockTranslator.load(MODEL)
    if DEST.exists():
        existing = read(DEST / "result.json")
        if existing["freeze_sha256"] != seal or any(
            digest(DEST / k) != v for k, v in existing["files"].items()
        ):
            raise ValueError("Existing path observations differ")
        return
    rows = []
    arrays = {}
    with np.load(RELEASE / "ordered_states.npz") as saved, ZipFile(
        RELEASE / "pixels.zip"
    ) as imgs:
        refs = corpus.references(freeze_path=freeze_path, freeze_sha256=seal)
        for i, (src, c, r) in enumerate(zip(inputs, cases, refs, strict=True)):
            if (
                src.id != c["id"]
                or r.id != c["id"]
                or sha256(src.png).hexdigest() != c["source"]
            ):
                raise ValueError("Source or reference identity mismatch")
            a = c["arms"]["ordered"]
            raw = imgs.read(a["png"] + ".png")
            if sha256(raw).hexdigest() != a["png"] or not r.target_pngs:
                raise ValueError("Missing output or canonical reference")
            target = r.target_pngs[0]
            diag = runtime.diagnose(src.png, target)
            start, end = saved["offsets"][i : i + 2]
            row, details = one_path(
                diag,
                r.target_keys[0],
                read_cells(raw, a["length"]),
                a["stop"],
                runtime.labels,
                saved["blocks"][start:end],
            )
            rows.append(
                dict(
                    id=src.id,
                    canonical_id=r.original_ids[0],
                    target_png=sha256(target).hexdigest(),
                    answer_png=a["png"],
                    alternatives=len(r.target_keys),
                    **row,
                )
            )
            arrays.update({f"r{i}_{k}": v for k, v in details.items()})
    with TemporaryDirectory(dir=DEST.parent) as temp:
        stage = Path(temp) / "evidence"
        stage.mkdir()
        stream = BytesIO()
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped:
            for row in rows:
                zipped.write(
                    (
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    ).encode()
                )
        (stage / "cases.jsonl.gz").write_bytes(stream.getvalue())
        np.savez_compressed(stage / "paths.npz", **arrays)
        save(
            stage / "result.json",
            dict(
                freeze_sha256=seal,
                script_sha256=digest(Path(__file__)),
                protocol_sha256=digest(PROTOCOL),
                files={n: digest(stage / n) for n in ("cases.jsonl.gz", "paths.npz")},
                summary=summarize(rows),
            ),
        )
        stage.rename(DEST)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    torch.set_num_threads(1)
    run(parser.parse_args().freeze_sha256)
