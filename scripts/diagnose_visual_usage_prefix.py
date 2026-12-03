"""Teacher-force attached usage definitions and verify the frozen greedy divergence."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image
import torch

from ilm.visual_lm import usage_writer as core
from scripts.assess_visual_usage import hashfile, require, save

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "references/evidence/visual_usage_writer"
JOIN = ROOT / "references/evidence/visual_usage_assessment"
DEST = ROOT / "references/evidence/visual_usage_prefix"
MODEL = ROOT / "models/visual_usage_writer"
REG = ROOT / "references/visual_usage_prefix_protocol.md"
THEORY = ROOT / "formal/ilm_theory/IlmTheory/Free.lean"
SPACE = sha256(bytes(1024)).hexdigest()
EOS = "EOS"
TOL = 2e-5
ARMS = ("conditioned", "head_only")


def native_archive(path):
    images, bank = {}, {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            raw = archive.read(member)
            key = sha256(raw).hexdigest()
            require(
                member.filename == key + ".png" and key not in images,
                "Invalid PNG membership",
            )
            with Image.open(BytesIO(raw)) as im:
                require(
                    im.mode == "L" and im.format == "PNG" and im.height == 32,
                    "Invalid native strip",
                )
                if im.width == 1:
                    require(im.getextrema() == (255, 255), "Invalid empty strip")
                    images[key] = ()
                else:
                    seq, blobs = core.read_image(im)
                    images[key] = seq
                    bank.update(blobs)
    return images, bank


def first_word(seq, ended):
    start = next((i for i, x in enumerate(seq) if x != SPACE), len(seq))
    end = next((i for i in range(start, len(seq)) if seq[i] == SPACE), len(seq))
    return tuple(seq[start:end]), end < len(seq) or ended


def observed(target, pixels, stop):
    require(
        stop in ("eos", "cap") and (stop != "cap" or len(pixels) == core.CAP),
        "Invalid stop",
    )
    events = (*pixels, EOS) if stop == "eos" else tuple(pixels)
    gold = (*target, EOS)
    idx = next((i for i, (a, b) in enumerate(zip(gold, events)) if a != b), None)
    word, _ = first_word(target, True)
    written, closed = first_word(pixels, stop == "eos")
    word_exact = bool(word) and closed and word == written
    if not closed and word[: len(written)] == written:
        word_exact = None
    if idx is None:
        exact = events == gold
        require(
            exact or stop == "cap" and len(events) < len(gold),
            "Impossible shared prefix",
        )
        return dict(
            stage="exact" if exact else "cap",
            matched_cells=min(len(target), len(pixels)),
            first_word=word_exact,
            position=None,
            event=None,
        ), events
    stage = (
        "early_eos"
        if events[idx] == EOS
        else "missed_eos"
        if gold[idx] == EOS
        else "wrong_cell"
    )
    return dict(
        stage=stage,
        matched_cells=idx,
        first_word=word_exact,
        position=idx,
        event=events[idx],
    ), events


def describe_events(logits, labels, gold):
    # All emittable surfaces, including EOS, share the same (1 - escape) factor.
    scores = logits.log_softmax(dim=-1).double() + math.log1p(-core.ESCAPE)
    maxima, winners = scores.max(dim=-1)
    index = {key: i for i, key in enumerate(labels)}
    missing = math.log(core.ESCAPE) - 1024 * math.log(256)
    rows = []
    for i, ref in enumerate(gold):
        j = index.get(ref)
        truth = missing if j is None else float(scores[i, j])
        rows.append(
            dict(
                winner=labels[int(winners[i])],
                ref_logp=truth,
                gap=float(maxima[i]) - truth,
                unseen=j is None,
            )
        )
    return rows, scores


def evaluate_arm(net, inv, labels, source, target, free, score):
    gold = (*target, EOS)
    target_ids = inv.ids_of(target)
    src = core.pad([source], "cpu")
    mem, mask = net.encode(src)

    def logits_at(prefix):
        prev = core.pad([(core.BOS, *prefix)], "cpu")
        return net.decode(mem, mask, prev)[0].float()

    events, _ = describe_events(logits_at(target_ids), labels, gold)
    path, frozen = observed(target, free["pixels"], free["stop"])
    i = path["position"]
    limit = i + 1 if i is not None else len(frozen)
    corrections = []
    for pos in range(limit):
        if events[pos]["winner"] != frozen[pos]:
            retried, values = describe_events(
                logits_at(target_ids[:pos])[-1:], labels, [gold[pos]]
            )
            archive_gap = float(values.max() - values[0, labels.index(frozen[pos])])
            kind = (
                "prefix_reproduced"
                if retried[0]["winner"] == frozen[pos]
                else "numerical_tie"
                if archive_gap <= TOL
                else "unresolved"
            )
            corrections.append(
                dict(
                    position=pos,
                    kind=kind,
                    archive_gap=archive_gap,
                    archived=frozen[pos],
                    single_prefix=retried[0]["winner"],
                )
            )
    avg = sum(e["ref_logp"] for e in events) / len(events)
    # A difference in decoder batching can perturb the published average slightly.
    require(
        math.isclose(avg, score, abs_tol=TOL, rel_tol=TOL),
        "Attached likelihood differs from release",
    )
    return dict(
        **path,
        teacher_first_miss=next(
            (
                i
                for i, (e, r) in enumerate(zip(events, gold, strict=True))
                if e["winner"] != r
            ),
            None,
        ),
        correct_steps=sum(e["winner"] == r for e, r in zip(events, gold, strict=True)),
        mean_logp=avg,
        frozen_mean_logp=score,
        checks=corrections,
        steps=events,
    )


def summarize(rows):
    result = {}
    for arm in ARMS:
        cases = [r[arm] for r in rows]
        gaps = [
            c["steps"][c["position"]]["gap"] for c in cases if c["position"] is not None
        ]
        matched = [c["matched_cells"] for c in cases]
        checks = Counter(chk["kind"] for c in cases for chk in c["checks"])
        eos_miss_gaps = [
            c["steps"][-1]["gap"] for c in cases if c["steps"][-1]["winner"] != EOS
        ]
        result[arm] = dict(
            n=len(cases),
            stages=dict(Counter(c["stage"] for c in cases)),
            first_cell=sum(c["position"] == 0 for c in cases),
            later_cell=sum(
                c["stage"] == "wrong_cell" and c["position"] > 0 for c in cases
            ),
            first_word=sum(c["first_word"] is True for c in cases),
            first_word_indeterminate=sum(c["first_word"] is None for c in cases),
            matched_cell_histogram=dict(Counter(matched)),
            median_matched_cells=median(matched),
            correct_steps=sum(c["correct_steps"] for c in cases),
            total_events=sum(len(c["steps"]) for c in cases),
            unseen_events=sum(e["unseen"] for c in cases for e in c["steps"]),
            first_tile_correct=sum(
                c["steps"][0]["winner"] == r["target_events"][0]
                for r, c in zip(rows, cases, strict=True)
            ),
            eos_correct=sum(c["steps"][-1]["winner"] == EOS for c in cases),
            median_gap_at_divergence=median(gaps) if gaps else None,
            median_first_gap=median(c["steps"][0]["gap"] for c in cases),
            median_terminal_gap=median(c["steps"][-1]["gap"] for c in cases),
            median_missed_eos_gap=median(eos_miss_gaps) if eos_miss_gaps else None,
            verified_frozen_prefixes=sum(not c["checks"] for c in cases),
            prefix_rechecks=dict(checks),
            max_abs_frozen_score_error=max(
                abs(c["mean_logp"] - c["frozen_mean_logp"]) for c in cases
            ),
        )
    pairs = [
        (r["conditioned"]["matched_cells"], r["head_only"]["matched_cells"])
        for r in rows
    ]
    result["matched_prefix_real_longer_equal_shorter"] = [
        sum(a > b for a, b in pairs),
        sum(a == b for a, b in pairs),
        sum(a < b for a, b in pairs),
    ]
    failures = [
        r["at_conditioned_failure"] for r in rows if r["at_conditioned_failure"]
    ]
    diffs = [f["conditioned_ref_logp_minus_head"] for f in failures]
    gaps = [f["conditioned_gap_minus_head"] for f in failures]
    result["at_conditioned_failure"] = dict(
        count=len(failures),
        winner_changed=sum(f["winner_changed"] for f in failures),
        head_correct=sum(f["head_correct"] for f in failures),
        ref_logp_up=sum(d > TOL for d in diffs),
        ref_logp_down=sum(d < -TOL for d in diffs),
        median_ref_logp_change=median(diffs) if diffs else None,
        gap_reduced=sum(d < -TOL for d in gaps),
        gap_enlarged=sum(d > TOL for d in gaps),
        median_gap_change=median(gaps) if gaps else None,
    )
    return result


def authenticate_freeze(freeze_sha):
    seal_path = GEN / "freeze.json"
    require(hashfile(seal_path) == freeze_sha, "Unauthenticated freeze")
    seal = json.loads(seal_path.read_bytes())
    require(
        set(seal["files"]) == {"emissions.json", "pixels.zip"}, "Incomplete panel files"
    )
    for n in ("emissions.json", "pixels.zip"):
        require(hashfile(GEN / n) == seal["files"][n], "Changed emission file")
    for name, expected in seal["bindings"].items():
        require(hashfile(ROOT / name) == expected, f"Changed production binding {name}")
    for path in [
        Path(core.__file__),
        *(
            MODEL / n
            for n in (
                "fit.json",
                "architecture.json",
                "writer.safetensors",
                "ink.bin.gz",
                "output.json",
            )
        ),
    ]:
        require(
            str(path.relative_to(ROOT)) in seal["bindings"],
            "Missing writer file binding",
        )


@torch.inference_mode()
def run(freeze_sha, join_sha):
    authenticate_freeze(freeze_sha)
    ledger_path = JOIN / "scores.jsonl.gz"
    require(hashfile(ledger_path) == join_sha, "Unauthenticated reference join")
    join = json.loads((JOIN / "score.json").read_bytes())
    require(
        join["files"][ledger_path.name] == join_sha
        and join["freeze_sha256"] == freeze_sha,
        "Join for another freeze",
    )
    cases = json.loads((GEN / "emissions.json").read_bytes())["cases"]
    with gzip.open(ledger_path, "rt") as f:
        attached = [json.loads(line) for line in f]
    require(
        len(cases) == len(attached) == len({c["id"] for c in cases}) == 204,
        "Incomplete panel",
    )
    images, bank = native_archive(GEN / "pixels.zip")
    net, inv = core.Writer.load(MODEL)
    inv.add(bank, bank)
    net.update_ink(inv)
    labels = [EOS] + [core.key(inv.blobs[i - core.OFFSET]) for i in inv.output]
    rows = []
    for c, a in zip(cases, attached, strict=True):
        require(c["id"] == a["id"] and len(c["examples"]) == 2, "Head or pair mismatch")
        head = inv.ids_of(images[c["head"]])
        for q, j, t in zip(c["examples"], a["examples"], a["targets"], strict=True):
            require(
                q["id"] == j["id"]
                and t == j["target"]
                and 0 <= t < len(c["candidates"]),
                "Attachment mismatch",
            )
            target_png = c["candidates"][t]["png"]
            target = images[target_png]
            row = dict(
                id=q["id"],
                head_id=c["id"],
                target_png=target_png,
                target_index=t,
                calibrated_correct=q["choices"]["calibrated"]["index"] == t,
                conditional_correct=q["choices"]["conditional"]["index"] == t,
                target_events=[*target, EOS],
            )
            for arm, law in (
                ("conditioned", "conditional"),
                ("head_only", "head_only"),
            ):
                info = q["free"][arm]
                pixels = images[info["png"]]
                require(info["length"] == len(pixels), "Frozen length mismatch")
                src = core.source(
                    head, inv.ids_of(images[q["png"]]) if arm == "conditioned" else ()
                )
                row[arm] = evaluate_arm(
                    net,
                    inv,
                    labels,
                    src,
                    target,
                    dict(pixels=pixels, stop=info["stop"]),
                    q["scores"][law][t],
                )
                row[arm].update(png=info["png"], stop=info["stop"])
                require(
                    (row[arm]["stage"] == "exact") == j["free"][arm]["exact"],
                    "Archived exact count differs",
                )
            i = row["conditioned"]["position"]
            row["at_conditioned_failure"] = None
            if i is not None:
                real, blind = (row[k]["steps"][i] for k in ARMS)
                row["at_conditioned_failure"] = dict(
                    position=i,
                    winner_changed=real["winner"] != blind["winner"],
                    head_correct=blind["winner"] == row["target_events"][i],
                    conditioned_ref_logp_minus_head=real["ref_logp"]
                    - blind["ref_logp"],
                    conditioned_gap_minus_head=real["gap"] - blind["gap"],
                )
            rows.append(row)
    ledger = gzip.compress(
        b"".join(
            (json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode()
            for r in rows
        ),
        mtime=0,
    )
    dest = DEST / "prefixes.jsonl.gz"
    save(dest, ledger)
    result = dict(
        freeze_sha256=freeze_sha,
        joined_ledger_sha256=join_sha,
        prefixes_sha256=hashfile(dest),
        protocol_sha256=hashfile(REG),
        analysis_sha256=hashfile(Path(__file__)),
        lean_sha256=hashfile(THEORY),
        heads=len(cases),
        examples=len(rows),
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        all=summarize(rows),
    )
    for subset in ("calibrated_correct", "conditional_correct"):
        selected = [r for r in rows if r[subset]]
        result[subset] = summarize(selected) if selected else None
    save(
        DEST / "result.json",
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--joined-ledger-sha256", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.freeze_sha256, args.joined_ledger_sha256)
