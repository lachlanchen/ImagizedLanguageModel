"""Fit a synchronous writer to pictured Wikipedia inputs and freeze every held reply."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo

import numpy as np

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter, save_literals
from ilm.visual_lm.visual_span_grammar import SpanGrammar
from scripts.evaluate_discourse_twins import binding
from scripts.train_discourse_twins import DATA, ROOT, digest, save_json, single_owner

WORK = ROOT / "artifacts/visual_span_grammar"
PUBLIC = ROOT / "references/evidence/visual_span_grammar"
PLAN = ROOT / "references/visual_span_grammar_protocol.md"
MANIFEST = "4af455aa29be725cda15a50f562933c2d23c96685b4ad4b527f9b763dba8c9bf"
TRAIN, HELD = 32768, 256
ARMS = ("reader", "fixed", "flexible")


def selected():
    training, held, fit_digest, held_digest = [], [], sha256(), sha256()
    with (DATA / "train.jsonl").open("rb") as stream:
        for i in range(TRAIN + HELD):
            raw = stream.readline()
            row = json.loads(raw)
            if row["id"] != i:
                raise ValueError("Source order differs from sealed release")
            if i < TRAIN:
                training.append((tuple(row["src"]), tuple(map(tuple, row["groups"]))))
                fit_digest.update(raw)
            else:
                held.append(row)
                held_digest.update(raw)
    return training, held, fit_digest.hexdigest(), held_digest.hexdigest()


def ink_reader(needed):
    tiles = np.load(DATA / "glyphs.npy", mmap_mode="r", allow_pickle=False)
    words = {}
    with (DATA / "words.jsonl").open() as source:
        for i, line in enumerate(source):
            if i in needed:
                words[i] = tuple(json.loads(line))
    if set(words) != needed or len(set(words.values())) != len(words):
        raise ValueError("Source word catalogue mismatch")

    @lru_cache(maxsize=2048)
    def word_ink(i):
        return b"".join(tiles[k].tobytes() for k in words[i])

    return word_ink


class Images:
    def __init__(self, archive):
        self.archive, self.saved = archive, set()

    def add(self, image):
        buf = BytesIO()
        image.save(buf, format="PNG", compress_level=3)
        blob = buf.getvalue()
        token = sha256(blob).hexdigest()
        if token not in self.saved:
            self.archive.writestr(ZipInfo(token + ".png"), blob)
            self.saved.add(token)
        return token


def evaluate(grammar, writer, word_ink, held, training, archive):
    fit_sources = {s for s, _ in training}
    cases = []
    images = Images(archive)
    for row in held:
        pages = row["src"], row["twin_src"]
        targets = row["groups"], row["twin_groups"]
        overlap = any(tuple(p) in fit_sources for p in pages)
        views = []
        for side, (src, gold) in enumerate(zip(pages, targets, strict=True)):
            original = [word_ink(w) for w in src]
            page = picture(original)
            if sum(read_runs(page), []) != original:
                raise ValueError("Input layout changed the word ink")
            gold_ink = [[word_ink(w) for w in g] for g in gold]
            view = dict(
                source=images.add(page),
                target=images.add(render_answer(gold_ink)),
                arms={},
            )
            for arm in ARMS:
                groups, rule = grammar.write(src, arm)
                emitted, deployed_rule = writer.answer(page, arm)
                raw = [[word_ink(w) for w in g] for g in groups]
                if (
                    deployed_rule != rule
                    or not np.array_equal(
                        np.asarray(emitted), np.asarray(render_answer(raw))
                    )
                    or sum(read_runs(emitted), []) != [w for g in raw for w in g]
                ):
                    raise ValueError(
                        f"Standalone replay disagrees at {row['id']}/{side}/{arm}"
                    )
                record = dict(
                    answer=images.add(emitted),
                    rule=rule,
                    lengths=list(map(len, groups)),
                    exact=[list(g) for g in groups] == gold,
                    bound=binding(row, groups, side),
                )
                if record["exact"] != (view["target"] == record["answer"]):
                    raise ValueError(
                        "Free exact-image score disagrees with optical groups"
                    )
                view["arms"][arm] = record
            views.append(view)
        cases.append(
            dict(id=row["id"], kind=row["kind"], overlaps_fit=overlap, views=views)
        )
    return cases, len(images.saved)


def aggregate(cases):
    def passed(c, arm, field):
        return all(v["arms"][arm][field] for v in c["views"])

    by_arm = {}
    for arm in ARMS:

        def stats(sub):
            scores = [v["arms"][arm] for c in sub for v in c["views"]]
            return dict(
                families=len(sub),
                both_exact=sum(passed(c, arm, "exact") for c in sub),
                both_bound=sum(passed(c, arm, "bound") for c in sub),
                original_exact=sum(c["views"][0]["arms"][arm]["exact"] for c in sub),
                edited_exact=sum(c["views"][1]["arms"][arm]["exact"] for c in sub),
                fallback_outputs=sum(s["rule"] is None for s in scores),
                both_rules_applied=sum(
                    all(v["arms"][arm]["rule"] is not None for v in c["views"])
                    for c in sub
                ),
            )

        matched = [
            c
            for c in cases
            if all(v["arms"][arm]["rule"] is not None for v in c["views"])
        ]
        by_arm[arm] = dict(
            all=stats(cases),
            exchange=stats([c for c in cases if c["kind"] == "exchange"]),
            hedge=stats([c for c in cases if c["kind"] == "hedge"]),
            matched=stats(matched),
            disjoint=stats([c for c in cases if not c["overlaps_fit"]]),
        )
    gains = sum(
        passed(c, "flexible", "exact") and not passed(c, "fixed", "exact")
        for c in cases
    )
    losses = sum(
        passed(c, "fixed", "exact") and not passed(c, "flexible", "exact")
        for c in cases
    )
    flex, fixed, read = [by_arm[a]["all"] for a in ("flexible", "fixed", "reader")]
    return dict(
        arms=by_arm,
        complete_gains=gains,
        complete_losses=losses,
        overlaps=sum(c["overlaps_fit"] for c in cases),
        extension_criterion=(
            flex["both_exact"] >= 16
            and flex["both_exact"] - fixed["both_exact"] >= 8
            and flex["both_bound"] > read["both_bound"]
        ),
    )


def main():
    WORK.mkdir(exist_ok=True)
    os.nice(10)
    signal.alarm(720)
    start = monotonic()
    with single_owner(WORK / "owner.lock"), TemporaryDirectory(dir=WORK) as scratch:
        stage = Path(scratch)
        result = PUBLIC / "result.json"
        if result.exists():
            raise FileExistsError(result)
        if digest(DATA / "manifest.json") != MANIFEST:
            raise ValueError("Expected the frozen million-pair visual corpus")
        manifest = json.loads((DATA / "manifest.json").read_text())
        for name in ("train.jsonl", "words.jsonl", "glyphs.npy"):
            if digest(DATA / name) != manifest["files"][name]:
                raise ValueError(f"Changed input: {name}")
        training, held, fit_hash, held_hash = selected()
        if len(set(s for s, a in training)) != TRAIN:
            raise ValueError("Unexpected repeated fit family")
        fit_start = monotonic()
        grammar = SpanGrammar.fit(training)
        fit_time = monotonic() - fit_start
        model_dir = stage / "model"
        model_dir.mkdir()
        grammar.save(model_dir / "grammar.json")
        literals = set(grammar.literal_ids())
        needed = set(literals)
        for row in held:
            for prefix in ("", "twin_"):
                needed.update(row[prefix + "src"])
                for g in row[prefix + "groups"]:
                    needed.update(g)
        word_ink = ink_reader(needed)
        save_literals(model_dir / "literals.zip", literals, word_ink)
        writer = SpanImageWriter(model_dir)
        with ZipFile(stage / "outputs.zip", "x") as archive:
            cases, unique_images = evaluate(
                grammar, writer, word_ink, held, training, archive
            )
        summary = aggregate(cases)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        elapsed = monotonic() - start
        if rss >= 3 * 2**30 or elapsed >= 720:
            raise RuntimeError("Registered host budget exceeded")
        code = [
            Path(__file__),
            ROOT / "ilm/visual_lm/visual_span_grammar.py",
            ROOT / "ilm/visual_lm/span_image_writer.py",
            ROOT / "scripts/evaluate_discourse_twins.py",
            ROOT / "ilm/visual_lm/natural_reason.py",
            ROOT / "ilm/visual_lm/grounded_ink.py",
            PLAN,
        ]
        record = dict(
            summary=summary,
            train_families=TRAIN,
            held_families=HELD,
            train_output_words=sum(len(g) for _, gs in training for g in gs),
            learned_rules=len(grammar.rules),
            unique_literal_images=len(literals),
            family_views=2 * HELD,
            arms=list(ARMS),
            native_deployment_replays=2 * HELD * len(ARMS),
            unique_pngs=unique_images,
            fit_seconds=fit_time,
            total_seconds=elapsed,
            peak_rss_bytes=rss,
            corpus_manifest_sha256=MANIFEST,
            fit_roster_sha256=fit_hash,
            held_roster_sha256=held_hash,
            code={str(p.resolve().relative_to(ROOT)): digest(p) for p in code},
            archive_sha256=digest(stage / "outputs.zip"),
            model={p.name: digest(p) for p in sorted(model_dir.iterdir())},
            licence=manifest["attribution"],
            cases=cases,
        )
        save_json(stage / "result.json", record)
        PUBLIC.mkdir(parents=True, exist_ok=True)
        if MODEL.exists():
            for p in model_dir.iterdir():
                if digest(MODEL / p.name) != digest(p):
                    raise ValueError(
                        "An earlier model occupies the deployment directory"
                    )
        else:
            model_dir.replace(MODEL)
        (stage / "outputs.zip").replace(PUBLIC / "outputs.zip")
        (stage / "result.json").replace(result)
        print(
            json.dumps(
                {**summary, "fit_seconds": fit_time, "elapsed": elapsed, "rss": rss},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
