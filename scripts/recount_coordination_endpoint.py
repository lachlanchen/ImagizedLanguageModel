"""Recount the committed endpoint trial from native PNG cells and release rows, without models."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import zip_longest
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import subprocess

from PIL import Image, ImageOps

from scripts.etym import prepare_coordination_endpoint as data
from scripts.etym.audit_discourse_coverage import read, require, save, sha

OUT = data.PUBLIC.parent
ARMS = ("learned", "one_word", "boundary")


def png_words(blob):
    with Image.open(BytesIO(blob)) as image:
        pixels = ImageOps.invert(image.convert("L"))
    width, height = pixels.size
    require(width % 32 == height % 32 == 0, "Broken cell grid")
    groups = [[]]
    for y in range(0, height, 32):
        words, run = [], []
        for x in range(0, width, 32):
            cell = pixels.crop((x, y, x + 32, y + 32))
            if cell.getbbox():
                run.append(cell.tobytes())
            elif run:
                words.append(b"".join(run))
                run.clear()
        if run:
            words.append(b"".join(run))
        if words:
            groups[-1].extend(words)
        else:
            require(groups[-1], "Empty sentence in image")
            groups.append([])
    require(groups[-1], "Empty last sentence")
    return tuple(map(tuple, groups))


def reference_span(source, targets, dot, vp):
    if not vp:
        return None
    left, right = targets
    for cut in range(1, len(source)):
        if source[:cut] + (dot,) != left:
            continue
        for resume in range(cut, len(source)):
            tail = source[resume:]
            if right[-len(tail) :] == tail:
                size = len(right) - len(tail)
                if (
                    1 <= resume - cut <= 3
                    and 1 <= size <= cut
                    and right == source[:size] + tail
                ):
                    return cut, resume, size
                break
    return None


def grade(answer, ref, label):
    out = dict(
        first=bool(answer) and answer[0] == ref[0],
        second=len(answer) >= 2 and answer[1] == ref[1],
        joint=answer == ref,
    )
    if label is not None:
        stop = label[2] + 1
        out["participant"] = len(answer) == 2 and answer[1][:stop] == ref[1][:stop]
    return out


def recount():
    freeze, result = read(OUT / "freeze.json"), read(OUT / "result.json")
    commit = result["frozen_commit"]
    freeze_path = (OUT / "freeze.json").relative_to(data.ROOT)
    frozen_blob = subprocess.check_output(
        ["git", "show", f"{commit}:{freeze_path}"], cwd=data.ROOT
    )
    require(
        sha256(frozen_blob).hexdigest()
        == sha(OUT / "freeze.json")
        == result["freeze_sha256"],
        "Freeze binding",
    )
    for name, h in freeze["files"].items():
        require(sha(OUT / name) == h, "Frozen output hash")
    prep = read(data.PUBLIC / "preparation.json")
    require(
        sha(data.ZIP) == prep["archive_sha256"]
        and sha(data.PUBLIC / "preparation.json") == freeze["preparation_sha256"]
        and sha(data.PUBLIC / data.LOC) == prep["roster_sha256"],
        "Release and roster binding",
    )
    require(sha(OUT / "scores.jsonl.gz") == result["scores_sha256"], "Scores seal")
    dot = data.old.render(".")
    nonces = tuple(data.old.render(s) for s in ("Zorvex", "Velorin"))
    counts = {
        name: {arm: Counter() for arm in ARMS}
        for name in ("all", "positive", "single", "multi", "negative")
    }
    groups, active = Counter(), Counter()
    pairs = {
        a: {
            m: [0, 0]
            for m in (
                "joint",
                "multi_participant",
                "paired_joint",
                "paired_participant",
            )
        }
        for a in ARMS[1:]
    }
    checks = Counter()
    with ZipFile(data.ZIP) as release, release.open(data.MEMBER) as raw, ZipFile(
        OUT / "answers.zip"
    ) as archive:
        rosters = [
            data.prior.records(p)
            for p in (
                data.PUBLIC / data.LOC,
                OUT / "emissions.jsonl.gz",
                OUT / "scores.jsonl.gz",
            )
        ]
        for loc, emit, reported in zip_longest(*rosters):
            require(
                loc and emit and reported and loc["id"] == emit["id"] == reported["id"],
                "Page ID",
            )
            raw.seek(loc["offset"])
            row = raw.read(loc["length"]).rstrip(b"\r\n")
            text, rest = row.split(b"\t", 1)
            require(
                sha256(text).hexdigest() == loc["source_text_sha256"], "Release address"
            )
            source = tuple(map(data.old.render, text.decode().split()))
            nonce = next(n for n in nonces if n not in source)
            changed_source = source[:1] + (nonce,) + source[2:]

            def pixels(h):
                blob = archive.read(h + ".png")
                require(sha256(blob).hexdigest() == h, "Image checksum")
                checks["decoded_png_instances"] += 1
                return png_words(blob)

            require(
                pixels(emit["original"]["source"]) == (source,)
                and pixels(emit["changed"]["source"]) == (changed_source,),
                "Frozen source pixels",
            )
            gold, label = None, None
            try:
                fields = rest.decode().split("\t")
                if (
                    len(fields) == 7
                    and not fields[0].strip()
                    and all(s.split() for s in fields[1:3])
                ):
                    gold = tuple(
                        tuple(map(data.old.render, s.split())) for s in fields[1:3]
                    )
                    label = reference_span(
                        source, gold, dot, fields[3] == "SINGLE_VP_COORD"
                    )
            except (UnicodeDecodeError, data.old.Unrenderable):
                pass
            require(
                bool(gold) == reported["valid"]
                and (list(label) if label else None) == reported["label"],
                "Reference label",
            )
            multi = bool(label and label[2] >= 2)
            panels = ["all"]
            if label:
                panels.extend(("positive", "multi" if multi else "single"))
            elif gold:
                panels.append("negative")
            metrics = {}
            for arm in ARMS:
                orig = pixels(emit["original"]["arms"][arm])
                flags = (
                    grade(orig, gold, label)
                    if gold
                    else dict(joint=False, first=False, second=False)
                )
                if multi:
                    changed = pixels(emit["changed"]["arms"][arm])
                    ref = tuple(t[:1] + (nonce,) + t[2:] for t in gold)
                    other = grade(changed, ref, label)
                    for k in ("joint", "participant"):
                        flags["changed_" + k] = other[k]
                        flags["paired_" + k] = other[k] and flags[k]
                require(
                    flags == reported[arm],
                    f"Native scores disagree on {loc['id']} {arm}",
                )
                metrics[arm] = flags
                for p in panels:
                    counts[p][arm].update(flags)
            for p in panels:
                groups[p] += 1
                active[p] += emit["original"]["plan"] is not None
            for arm, table in pairs.items():
                for m, tally in table.items():
                    if m != "joint" and not multi:
                        continue
                    k = "participant" if m == "multi_participant" else m
                    a, b = metrics["learned"][k], metrics[arm][k]
                    tally[0] += a and not b
                    tally[1] += b and not a
            checks["rows"] += 1
    require(checks["rows"] == 512, "Incomplete cohort")
    for p, table in counts.items():
        reported = result["panels"][p]
        require(
            groups[p] == reported["n"] and active[p] == reported["activated"],
            "Panel denominator",
        )
        require(
            all(dict(c) == reported["correct"][arm] for arm, c in table.items()),
            "Panel totals",
        )
    for arm, table in pairs.items():
        for m, (wins, losses) in table.items():
            n = wins + losses
            p = min(
                1.0, sum(comb(n, i) for i in range(min(wins, losses) + 1)) * 2 / (2**n)
            )
            require(
                dict(gains=wins, losses=losses, p=p) == result["paired"][arm][m],
                "Paired recount",
            )
    receipt = dict(
        freeze_sha256=result["freeze_sha256"],
        result_sha256=sha(OUT / "result.json"),
        code_sha256=sha(Path(__file__)),
        counts=checks,
        panels=counts,
        activated=active,
        denominators=groups,
        paired_gains_losses=pairs,
        verified=True,
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        p = Path(tmp) / "independent_recount.json"
        save(p, receipt)
        dest = OUT / p.name
        require(not dest.exists() or sha(p) == sha(dest), "Existing recount differs")
        p.replace(dest)
    print(checks, flush=True)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    recount()
