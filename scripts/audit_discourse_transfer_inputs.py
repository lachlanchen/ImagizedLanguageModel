"""Audit the sealed dictionary transfer's optical interface, using only CPU inference."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import chain
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
from ilm.visual_lm.discourse_actions import BREAK, STOP, WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs, shape
from scripts.etym.audit_discourse_coverage import require, sha, save
from scripts.natural_reason_data import glyph
from scripts.transfer_discourse_twins import inputs, RELEASES
from scripts.train_discourse_twins import ROOT, WORK, DATA

ARMS = ("ordinary", "paired")
MODELS = ROOT / "models/discofuse_visual_twins"
TRANSFER = WORK / "dictionary-transfer"
PUBLIC = ROOT / "references/evidence/discofuse_transfer_input"
RESULT_SHA = "6732ca83b46e2999bba4191620848ab86b2c8f5f900df79020b8db6fea9d9893"
RELEASE = ROOT / "references/evidence/discofuse_paired_writer/terminal/release.json"
RELEASE_SHA = "df54bfa862892060400764aed0f3ecf84e1cfa7a7562f47974a1b92bd3b9ca03"


def digest(blob):
    return sha256(blob).hexdigest()


def png(im):
    f = BytesIO()
    im.save(f, format="PNG")
    return f.getvalue()


def runs(blob):
    with Image.open(BytesIO(blob)) as im:
        return read_runs(im)


def panel(case):
    return case.split("/", 1)[0]


def bounds(xs):
    return dict(min=min(xs), max=max(xs))


def ending(cells, index, terminals):
    if cells[-1] in terminals:
        mark = terminals[cells[-1]]
        if len(cells) == 1:
            return "standalone_" + mark
        if all(i in index.edits.marks for i in cells):
            return "punctuation_only_sequence_ending_" + mark
        return "attached_" + mark
    if cells[-1] in index.edits.marks:
        return "other_final_punctuation"
    return "unmarked"


def terminal_cycle(trace):
    """Longest periodic suffix, period 1..16, requiring at least three periods and 12 steps."""
    best = (0, 0)
    for period in range(1, min(16, len(trace) // 3) + 1):
        k = period
        while k < len(trace) and trace[-k - 1] == trace[-k - 1 + period]:
            k += 1
        if k >= max(12, 3 * period) and k > best[0]:
            best = (k, period)
    return best


def cli(arm, blob, reference):
    with TemporaryDirectory() as folder:
        page = Path(folder) / "source.png"
        out = Path(folder) / "answer.png"
        page.write_bytes(blob)
        cmd = [
            sys.executable,
            "-m",
            "scripts.evaluate_discourse_twins",
            "write",
            "--device",
            "cpu",
            "--arm",
            arm,
            "--work",
            str(MODELS),
            "--page",
            str(page),
            "--output",
            str(out),
        ]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True)
        answer = out.read_bytes()
        with Image.open(BytesIO(answer)) as a, Image.open(BytesIO(reference)) as b:
            equal = (
                a.size == b.size
                and a.convert("L").tobytes() == b.convert("L").tobytes()
            )
        return dict(
            input_sha256=digest(blob),
            output_sha256=digest(answer),
            reference_sha256=digest(reference),
            same_pixels=equal,
            same_bytes=answer == reference,
            **json.loads(result.stdout),
        )


def bindings():
    require(
        sha(TRANSFER / "scoring/result.json") == RESULT_SHA
        and sha(RELEASE) == RELEASE_SHA,
        "Sealed receipts changed",
    )
    grade = json.loads((TRANSFER / "scoring/result.json").read_bytes())
    for name, h in grade["packet_sha256"].items():
        require(sha(TRANSFER / name) == h, "Changed scored input")
    ledger = json.loads((TRANSFER / "emissions.json").read_bytes())
    release = json.loads(RELEASE.read_bytes())
    require(
        ledger["sources"] == grade["sources"] == RELEASES
        and ledger["weights"] == grade["weights"],
        "Sealed sources/weights differ",
    )
    bound = {}
    for arm in ARMS:
        r = release["arms"][arm]["weights"]
        for name in ("model.safetensors", "motors.zip", "complete.json"):
            require(sha(MODELS / arm / name) == r[name], "Released bundle mismatch")
        require(r["model.safetensors"] == ledger["weights"][arm], "Weights differ")
        bound[arm] = {
            k: r[k] for k in ("model.safetensors", "motors.zip", "complete.json")
        }
        with ZipFile(MODELS / arm / "motors.zip") as z:
            bound[arm]["motor_members"] = {
                name: digest(z.read(name)) for name in z.namelist()
            }
    require(
        bound["ordinary"]["motor_members"] == bound["paired"]["motor_members"],
        "Different optical bank contents",
    )
    prepared = ROOT / "references/evidence/discofuse_paired_writer/manifest.json"
    require(sha(prepared) == release["dataset_manifest"], "Training manifest mismatch")
    m = json.loads(prepared.read_bytes())
    for name in (
        "glyphs.npy",
        "words.jsonl",
        "edits.json",
        "bank_ids.npy",
        "features.npy",
        "train.jsonl",
    ):
        require(sha(DATA / name) == m["files"][name], "Changed training input")
    return ledger, dict(
        scored_result=RESULT_SHA,
        terminal_release=RELEASE_SHA,
        scored_packet=grade["packet_sha256"],
        source_archives=RELEASES,
        models=bound,
        prepared_manifest=sha(prepared),
    )


def punctuation(words, index):
    marks = index.edits.marks
    standalone = attached = 0
    for w, count in words.items():
        cells = index.words[w]
        if all(c in marks for c in cells):
            standalone += count
        elif any(c in marks for c in cells):
            attached += count
    return dict(punctuation_only_runs=standalone, mixed_punctuation_runs=attached)


def train_reference(index):
    freq = Counter()
    endings = Counter()
    target1 = Counter()
    target2 = Counter()
    first = Counter()
    lengths = Counter()
    terminals = {
        index.tile_ids[glyph(ch)]: name
        for ch, name in ((".", "period"), ("?", "question"), ("!", "exclamation"))
    }
    upper = {index.tile_ids[glyph(ch)] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    lower = {index.tile_ids[glyph(ch)] for ch in "abcdefghijklmnopqrstuvwxyz"}

    def cap(seq):
        return (
            "ascii_upper"
            if seq[0] in upper
            else "ascii_lower"
            if seq[0] in lower
            else "other"
        )

    @lru_cache(maxsize=65536)
    def end(w):
        return ending(index.words[w], index, terminals)

    controls = []
    with (DATA / "train.jsonl").open("rb") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            require(row["id"] == i, "Training ordering")
            s = row["src"]
            if i == 0 or (
                len(index.words[s[-1]]) > 1
                and index.words[s[-1]][-1] == index.edits.period
            ):
                controls.append(row)
            freq.update(s)
            first[cap(index.words[s[0]])] += 1
            lengths[len(s)] += 1
            endings[end(s[-1])] += 1
            target1[end(row["groups"][0][-1])] += 1
            target2[end(row["groups"][1][-1])] += 1
    require(i + 1 == 1000000, "Incomplete original training population")
    training_glyphs = set(chain.from_iterable(index.words[i] for i in freq))
    return (
        freq,
        training_glyphs,
        cap,
        end,
        controls,
        dict(
            originals=i + 1,
            words=sum(freq.values()),
            **punctuation(freq, index),
            length=bounds(lengths),
            first=first,
            source_ending=endings,
            first_target_ending=target1,
            second_target_ending=target2,
        ),
    )


def check_inputs(records, full, motors):
    freq, glyphs, cap, end, controls, training = train_reference(full)
    expected_words = len(full.base_features)
    palette_size = len(motors.tiles)
    require(np.array_equal(full.tiles, motors.tiles), "Exported palette order differs")
    require(full.edits.as_dict() == motors.edits.as_dict(), "Motor grammar differs")
    require(
        [full.words[i] for i in full.bank_ids]
        == [motors.words[i] for i in motors.bank_ids],
        "Bank order differs",
    )
    require(
        np.array_equal(
            full.features_for(full.bank_ids), motors.features_for(motors.bank_ids)
        ),
        "Bank features differ",
    )
    bank = set(full.bank_ids)
    cases = {}
    groups = defaultdict(list)
    for case, page, _, selected in records:
        ls = runs(selected)
        words = sum(ls, [])
        ids = [full.read_word(w) for w in words]
        mini = [motors.read_word(w) for w in words]
        feats = motors.features_for(mini)
        require(
            words
            and np.array_equal(full.features_for(ids), feats)
            and np.array_equal(feats, np.stack([shape(w) for w in words])),
            "Feature values differ",
        )
        require(
            all(
                full.word_ink(a) == motors.word_ink(b) == w
                for a, b, w in zip(ids, mini, words, strict=True)
            ),
            "Word ink differs",
        )
        page_words = sum(runs(page), [])
        n = len(words)
        cell_ids = list(chain.from_iterable(full.words[i] for i in ids))
        subseq = iter(page_words)
        info = dict(
            words=n,
            cells=len(cell_ids),
            **punctuation(Counter(ids), full),
            unseen_palette_cells=sum(i >= palette_size for i in cell_ids),
            unseen_train_cells=sum(i not in glyphs for i in cell_ids),
            unseen_train_words=sum(i not in freq for i in ids),
            not_in_catalog=sum(i >= expected_words for i in ids),
            bank_words=sum(i in bank for i in ids),
            blank_lines=sum(not line for line in ls),
            over_word_limit=any(len(w) // 1024 > 48 for w in words),
            over_page_limit=n > 96,
            longer_than_observed_train_max=n > training["length"]["max"],
            contiguous_parent=any(
                page_words[i : i + n] == words for i in range(len(page_words) - n + 1)
            ),
            ordered_parent=all(any(x == w for x in subseq) for w in words),
            first=cap(full.words[ids[0]]),
            ending=end(ids[-1]),
        )
        groups[panel(case)].append(info)
        cases[case] = words
    summaries = {}
    for p, rows in groups.items():
        sums = Counter()
        for r in rows:
            sums.update({k: v for k, v in r.items() if k not in ("first", "ending")})
        summaries[p] = dict(
            pages=len(rows),
            totals=sums,
            source_words=bounds([r["words"] for r in rows]),
            first=Counter(r["first"] for r in rows),
            ending=Counter(r["ending"] for r in rows),
        )
    return (
        cases,
        training,
        controls,
        dict(
            panels=summaries,
            palette_glyphs=palette_size,
            prepared_words=expected_words,
            bank_words=len(bank),
            feature_components=feats.shape[-1],
        ),
    )


def trace_audit(ledger, cases, answers):
    stats = defaultdict(
        lambda: dict(
            counts=Counter(),
            cycles=Counter(),
            breaks=Counter(),
            first_break=Counter(),
            cycle_lengths=[],
            unique_words=[],
        )
    )
    # The emitter retains one index per writer, mutating it in the randomized packet order.
    for arm in ARMS:
        index = WordImages.from_motors(MODELS / arm / "motors.zip")
        for item in ledger:
            if item["arm"] != arm:
                continue
            case = item["case"]
            src = [index.read_word(w) for w in cases[case]]
            reachable = set(
                chain.from_iterable(index.variants(w) for w in index.bank_ids + src)
            )
            trace = item["trace"]
            seq = trace["trace"]
            require(
                len(seq) == len(trace["logp"]) == trace["steps"]
                and trace["stopped"] == (seq[-1] == STOP),
                "Trace accounting",
            )
            require(
                STOP not in seq[:-1] and set(seq) <= (reachable | {STOP, BREAK}),
                "Unreachable surface/control in sealed trace",
            )
            groups = [[]]
            for w in seq:
                if w == BREAK:
                    groups.append([])
                elif w != STOP:
                    groups[-1].append(index.word_ink(w))
            blob = answers.read(f"{case}/{arm}.png")
            require(
                digest(blob) == item["pixels_file_sha256"]
                and png(render_answer(groups)) == blob,
                "Saved trace does not draw archived PNG",
            )
            length, period = terminal_cycle(seq)
            d = stats[(panel(case), arm)]
            steps = seq.count(BREAK)
            d["counts"].update(
                pages=1,
                stops=int(trace["stopped"]),
                at_limit=len(seq) == 100,
                with_break=bool(steps),
                total_breaks=steps,
                periodic_suffix=bool(period),
                final_token_is_last_source=seq[-1] == src[-1],
                at_least_one_repeated_word=sum(w >= 0 for w in seq)
                > len({w for w in seq if w >= 0}),
            )
            d["breaks"][steps] += 1
            if steps:
                d["first_break"][seq.index(BREAK) + 1] += 1
            if period:
                d["cycles"][period] += 1
                d["cycle_lengths"].append(length)
            d["unique_words"].append(len({w for w in seq if w >= 0}))
    return {
        p: {
            a: dict(
                counts=d["counts"],
                breaks_per_page=d["breaks"],
                terminal_period=d["cycles"],
                first_break_step_histogram=d["first_break"],
                periodic_tail_steps=bounds(d["cycle_lengths"])
                if d["cycle_lengths"]
                else None,
                distinct_output_words=bounds(d["unique_words"]),
            )
            for (panel_name, a), d in stats.items()
            if p == panel_name
        }
        for p in sorted({p for p, a in stats})
    }


def run():
    start = monotonic()
    ledger, bound = bindings()
    records = inputs()
    lookup = {(r["case"], r["arm"]): r for r in ledger["ledger"]}
    require(
        len(lookup) == len(ledger["ledger"]) == 144
        and len({r[0] for r in records}) == 48,
        "Incomplete ledger",
    )
    tests = []
    with ZipFile(TRANSFER / "answers.zip") as answers:
        for case, page, q, selected in records:
            require(
                answers.read(case + "/reader.png") == selected,
                "Selected source differs from archived parent reply",
            )
        for p in ("origin", "natural-edits"):
            case, _, _, source = next(r for r in records if panel(r[0]) == p)
            for a in ARMS:
                actual = cli(a, source, answers.read(f"{case}/{a}.png"))
                t = lookup[(case, a)]["trace"]
                require(
                    actual["same_bytes"]
                    and actual["stopped"] == t["stopped"]
                    and actual["steps"] == t["steps"]
                    and actual["sentences"] == 1 + t["trace"].count(BREAK),
                    "CLI result mismatch",
                )
                tests.append(dict(panel=p, case=case, arm=a, **actual))
        print("Four public CLI replays verified", flush=True)
        full = WordImages(DATA)
        motors = WordImages.from_motors(MODELS / "paired/motors.zip")
        cases, training, training_rows, optical = check_inputs(records, full, motors)
        controls = []
        for row in training_rows:
            control_src = png(picture([full.word_ink(i) for i in row["src"]]))
            target = png(
                render_answer([[full.word_ink(i) for i in g] for g in row["groups"]])
            )
            terminal = full.words[row["src"][-1]]
            controls.append(
                dict(
                    training_original_id=row["id"],
                    final_run_cells=len(terminal),
                    final_run_only_punctuation=all(
                        i in full.edits.marks for i in terminal
                    ),
                    arms={a: cli(a, control_src, target) for a in ARMS},
                )
            )
        traces = trace_audit(ledger["ledger"], cases, answers)
    files = (
        "scripts/audit_discourse_transfer_inputs.py",
        "scripts/transfer_discourse_twins.py",
        "scripts/evaluate_discourse_twins.py",
        "ilm/visual_lm/discourse_actions.py",
        "ilm/visual_lm/discofuse_writer.py",
        "ilm/visual_lm/natural_reason.py",
        "scripts/etym/prepare_discourse_twins.py",
    )
    receipt = dict(
        bindings=bound,
        source_files={f: sha(ROOT / f) for f in files},
        cli=tests,
        optical=optical,
        training_originals=training,
        training_original_cli=controls,
        training_cli_selection="First prepared original plus every original ending in a multi-cell run with final period glyph.",
        trace_reconstruction=traces,
        periodicity="Longest exact terminal cycle of period 1 through 16 including controls, at least three complete periods and at least twelve emitted steps.",
        seconds=monotonic() - start,
        affinity=sorted(os.sched_getaffinity(0)),
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    receipt = json.loads(json.dumps(receipt))
    dest = PUBLIC / "audit.json"
    if dest.exists():
        old = json.loads(dest.read_bytes())
        require(
            all(
                v == old[k]
                for k, v in receipt.items()
                if k not in ("seconds", "affinity", "rss_bytes")
            ),
            "Existing audit differs",
        )
    else:
        PUBLIC.mkdir(exist_ok=True, parents=True)
        save(dest, receipt)
    print("Audit complete", flush=True)


if __name__ == "__main__":
    run()
