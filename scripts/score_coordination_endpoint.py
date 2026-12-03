"""Grade the committed PNG freeze against official DiscoFuse validation addresses."""

from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile
import subprocess

from ilm.visual_lm.coordination_endpoint import supervision
from ilm.visual_lm.grounded_ink import render_answer
from scripts.etym import prepare_opening_choice as data
from scripts.etym.prepare_coordination_endpoint import source_fields
from scripts.etym.audit_discourse_coverage import (
    line,
    packed,
    read,
    require,
    save,
    sha,
    split,
)
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.fit_coordination_endpoint import census, OUT, RAW, ROOT, resources
from scripts.read_event_arguments import ink_png
from scripts.train_visual_clause_splice import native_scores

ARMS = ("learned", "one_word", "boundary")
DOT = data.old.render(".")


def grade(groups, targets, label):
    scores = native_scores(groups, targets)
    if label:
        k = label[2]
        scores["participant"] = (
            len(groups) == 2 and groups[1][: k + 1] == targets[1][: k + 1]
        )
    return scores


def test_pair(gain, loss):
    n = gain + loss
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n)


def paired(rows, comparator, metric):
    pairs = [(r["learned"][metric], r[comparator][metric]) for r in rows]
    gain = sum(a and not b for a, b in pairs)
    loss = sum(b and not a for a, b in pairs)
    return dict(gains=gain, losses=loss, p=test_pair(gain, loss))


def decode(z, h):
    blob = z.read(h + ".png")
    require(sha256(blob).hexdigest() == h, "Changed frozen PNG")
    return tuple(map(tuple, groups_from_png(blob)))


def held_fields(raw, loc):
    text, other = source_fields(raw)
    require(
        not other.strip()
        and sha256(text.encode()).hexdigest() == loc["source_text_sha256"],
        "Changed source text at frozen address",
    )
    try:
        fields = split(raw)
    except UnicodeDecodeError:
        fields = []
    return fields if len(fields) == 8 else [text, other]


def score_page(z, record, fields, band=False):
    source = tuple(map(data.old.render, fields[0].split()))
    orig = record["original"]
    require(
        decode(z, orig["source"]) == (source,), "Reference address and source differ"
    )
    malformed = len(fields) != 8
    row = dict(
        id=record["id"],
        type="malformed" if malformed else fields[4],
        activated=orig["plan"] is not None,
    )
    targets = ()
    try:
        targets = tuple(tuple(map(data.old.render, t.split())) for t in fields[2:4])
    except data.old.Unrenderable:
        pass
    if not targets or not all(targets):
        row.update(
            valid=False,
            excluded="malformed" if malformed else "unrenderable_or_empty_target",
            label=None,
        )
        for arm in ARMS:
            row[arm] = dict(joint=False, first=False, second=False)
        return row
    row["valid"] = True
    label = supervision(source, *targets, DOT, fields[4])
    row["label"] = label
    row["reference"] = sha256(ink_png(render_answer(targets))).hexdigest()
    changed = None
    if not band and label and label[2] >= 2:
        imgs = decode(z, record["changed"]["source"])
        changed_src = imgs[0]
        require(
            len(imgs) == 1
            and changed_src[:1] + changed_src[2:] == source[:1] + source[2:]
            and changed_src[1] not in source
            and sha256(changed_src[1]).hexdigest() == record["nonce_sha256"],
            "Changed source address mismatch",
        )
        changed = tuple(t[:1] + changed_src[1:2] + t[2:] for t in targets)
        row["changed_reference"] = sha256(ink_png(render_answer(changed))).hexdigest()
    for arm in ARMS:
        g = decode(z, orig["arms"][arm])
        scores = grade(g, targets, label)
        require(
            scores["joint"] == (row["reference"] == orig["arms"][arm]),
            "Reference PNG disagreement",
        )
        if changed:
            b = grade(decode(z, record["changed"]["arms"][arm]), changed, label)
            require(
                b["joint"]
                == (row["changed_reference"] == record["changed"]["arms"][arm]),
                "Changed reference PNG disagreement",
            )
            for metric in ("joint", "participant"):
                scores["changed_" + metric] = b[metric]
                scores["paired_" + metric] = b[metric] and scores[metric]
        row[arm] = scores
        if band:
            lookup = {
                data.old.render(token): token
                for text in [fields[0], *fields[2:4], "He The ."]
                for token in text.split()
            }
            row.setdefault("rendered_reading", {})[arm] = [
                " ".join(lookup.get(w, "[unknown image]") for w in clause)
                for clause in g
            ]
    if band:
        row["source_text"] = fields[0]
        row["target_text"] = fields[2:4]
    return row


def panel(rows):
    totals = {
        a: {
            k: sum(r[a].get(k, False) for r in rows)
            for k in sorted({k for r in rows for k in r[a]})
        }
        for a in ARMS
    }
    return dict(
        n=len(rows), activated=sum(r["activated"] for r in rows), correct=totals
    )


def main():
    start = monotonic()
    resources()
    file = OUT / "freeze.json"
    require(not (OUT / "result.json").exists(), "Scores already published")
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(file)], cwd=ROOT, text=True
    ).strip()
    require(bool(commit), "Commit complete free emissions before scoring")
    original = subprocess.check_output(
        ["git", "show", f"{commit}:{file.relative_to(ROOT)}"], cwd=ROOT
    )
    require(file.read_bytes() == original, "Changed committed freeze")
    frozen = read(file)
    prep = OUT / "data/preparation.json"
    roster = OUT / "data/source_roster.jsonl.gz"
    require(
        sha(prep) == frozen["preparation_sha256"]
        and sha(roster) == read(prep)["roster_sha256"],
        "Changed source-only roster",
    )
    require(sha(OUT / "fit.json") == frozen["fit_sha256"], "Changed training receipt")
    for name, h in frozen["files"].items():
        require(sha(OUT / name) == h, "Changed frozen output " + name)
    require(
        sha(RAW) == read(OUT / "fit.json")["train_archive_sha256"],
        "Raw archive hash changed",
    )
    scores = []
    with ZipFile(OUT / "answers.zip") as z, ZipFile(RAW) as raw:
        with raw.open("discofuse_v1/wikipedia/dev.tsv") as member:
            for item, loc in zip(
                data.records(OUT / "emissions.jsonl.gz"),
                data.records(roster),
                strict=True,
            ):
                require(
                    all(item[k] == loc[k] for k in ("id", "row", "offset", "length")),
                    "Unbound held address",
                )
                member.seek(item["offset"])
                raw_row = member.read(item["length"])
                graded = score_page(z, item, held_fields(raw_row, loc))
                scores.append(dict(graded, row_sha256=sha256(raw_row).hexdigest()))
        loc = next(
            r
            for r in data.records(census.DATA / "train.locators.jsonl.gz")
            if r[0] == 33075
        )
        with raw.open("discofuse_v1/wikipedia/train.tsv") as member:
            member.seek(loc[2])
            line_bytes = member.read(loc[3])
            require(sha256(line_bytes).hexdigest() == loc[4], "Band row changed")
        band = score_page(
            z,
            dict(id="band/33075", original=frozen["band"]),
            split(line_bytes),
            band=True,
        )
    require(
        len({r["id"] for r in scores}) == len(scores) == 512, "Incomplete denominator"
    )
    positive = [r for r in scores if r["label"]]
    multi = [r for r in positive if r["label"][2] >= 2]
    single = [r for r in positive if r["label"][2] == 1]
    neg = [r for r in scores if r["valid"] and not r["label"]]
    panels = {
        k: panel(rows)
        for k, rows in dict(
            all=scores, positive=positive, multi=multi, single=single, negative=neg
        ).items()
    }
    pairs = {
        c: dict(
            joint=paired(scores, c, "joint"),
            multi_participant=paired(multi, c, "participant"),
            paired_joint=paired(multi, c, "paired_joint"),
            paired_participant=paired(multi, c, "paired_participant"),
        )
        for c in ARMS[1:]
    }

    def wins(pair):
        return pair["gains"] > pair["losses"]

    qualifies = (
        all(
            wins(p["joint"])
            and wins(p["multi_participant"])
            and wins(p["paired_participant"])
            for p in pairs.values()
        )
        and pairs["one_word"]["joint"]["p"] <= 0.05
        and wins(pairs["one_word"]["paired_joint"])
    )
    with TemporaryDirectory(dir=OUT) as td:
        dest = Path(td) / "scores.jsonl.gz"
        with packed(dest) as f:
            for item in scores:
                f.write(line(item))
        result = dict(
            frozen_commit=commit,
            freeze_sha256=sha(file),
            score_code_sha256=sha(Path(__file__)),
            scores_sha256=sha(dest),
            panels=panels,
            paired=pairs,
            qualifies=qualifies,
            band=band,
            types=dict(Counter(r["type"] for r in scores)),
            unscorable=sum(not r["valid"] for r in scores),
            seconds=monotonic() - start,
            resources=resources(),
            attribution=frozen["attribution"],
        )
        save(dest.parent / "result.json", result)
        dest.replace(OUT / dest.name)
        (dest.parent / "result.json").replace(OUT / "result.json")
    print(panels["all"], pairs, flush=True)


if __name__ == "__main__":
    main()
