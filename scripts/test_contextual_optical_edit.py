"""Pictured evaluation of keeping or rewriting an English phrase in context."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.optical_rewrite import OpticalRewrite, optical_words
from ilm.visual_lm.reason_passage import PassageReader
from scripts.fit_grounded_optical_rewrite import (
    MODEL,
    READER,
    Pictures,
    as_png,
    file_hash,
    raster,
    write_json,
)
from scripts.natural_reason_data import QUESTION, ROOT, page, runs, word
from scripts.paired_visual_reasons import examples

NAME = "contextual_optical_edit"
WORK = ROOT / "artifacts" / NAME
RESULT = ROOT / "references/evidence" / NAME
MODELS = ROOT / "models" / NAME
TSV = ROOT / "data/wiki_split_source/validation.tsv"
TSV_HASH = "63931ff45b7d95d60480bdcd466d69894fc02a0ec975cab8d0955e9b8cceb922"
OLD = ROOT / "artifacts/grounded_optical_rewrite"
ARMS = ("copy", "always", "rule", "context")


def read(path):
    return json.loads(path.read_bytes())


def hexkey(text):
    return sha256(text.encode()).hexdigest()


def pinned(path, sha):
    if file_hash(path) != sha:
        raise ValueError(f"Digest mismatch for {path}")


def prepare():
    if (RESULT / "sources.json").exists():
        raise FileExistsError("The sources have already been frozen")
    pinned(TSV, TSV_HASH)
    asset = ROOT / "data/asset_valid/asset.valid.orig"
    manifest = read(ROOT / "references/evidence/grounded_optical_rewrite/upstream.json")
    pinned(asset, manifest["files"][asset.name]["sha256"])

    def norm(s):
        return " ".join(s.casefold().split())

    known = {norm(s) for s in asset.read_text().splitlines()}
    choices = {}
    omitted = Counter()
    for index, line in enumerate(TSV.read_text().splitlines()):
        text, sep, _ = line.partition("\t")
        if not sep or not text.strip():
            raise ValueError(f"Missing source at row {index}")
        ident = norm(text)
        if ident in known:
            omitted["asset_overlap"] += 1
        elif ident in choices:
            omitted["duplicate"] += 1
        else:
            choices[ident] = (index, text)
    chosen = sorted(choices, key=lambda s: hexkey("context-ink-edit-1|" + s))[:1000]
    WORK.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    sources = []
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(tmp / "inputs.zip", "w") as z:
            images = Pictures(z)

            def add(key, text, image, **meta):
                name = images.put(key + "/page.png", as_png(image))
                sources.append(
                    dict(
                        case=key,
                        source=text,
                        member=name,
                        png=images.hashes[name],
                        **meta,
                    )
                )

            for rank, key in enumerate(chosen):
                i, text = choices[key]
                ink = runs(text)
                if len(ink) != len(text.split()):
                    raise ValueError(f"An invisible word in source {i}")
                add(f"wiki/{rank:04d}", text, picture(ink), index=i)
            q = images.put("question.png", as_png(picture(runs(QUESTION))))
            for i, (orig, edited, _) in enumerate(examples("development")):
                for ver, row in [("original", orig), ("edited", edited)]:
                    add(
                        f"etym/{i:02d}/{ver}",
                        row["source"],
                        page(row),
                        head=row["head"],
                        version=ver,
                    )
        write_json(tmp / "sources.json", sources)
        for name in ["inputs.zip", "sources.json"]:
            (tmp / name).replace(WORK / name)
    write_json(
        RESULT / "sources.json",
        dict(
            tsv=TSV_HASH,
            asset=file_hash(asset),
            omitted=omitted,
            wiki=len(chosen),
            etym=len(sources) - len(chosen),
            inputs=file_hash(WORK / "inputs.zip"),
            sources=file_hash(WORK / "sources.json"),
            question=q,
            locators=[dict(row=choices[k][0], key=hexkey(k)) for k in chosen],
        ),
    )


def evaluate():
    from ilm.visual_lm.contextual_rewrite import ContextualRewrite

    out = RESULT / "emissions.json"
    if out.exists():
        raise FileExistsError(out)
    cohort = read(RESULT / "sources.json")
    for name, key in [("inputs.zip", "inputs"), ("sources.json", "sources")]:
        pinned(WORK / name, cohort[key])
    fit = read(ROOT / "references/evidence/grounded_optical_rewrite/fit.json")
    pinned(MODEL, fit["rules"])
    pinned(OLD / "readback.json", fit["private"]["readback.json"])
    names = read(OLD / "readback.json")
    models = {
        "always": OpticalRewrite(MODEL),
        **{arm: ContextualRewrite(MODEL, MODELS, arm) for arm in ("rule", "context")},
    }
    reader = PassageReader(READER)
    pinned(
        READER,
        read(ROOT / "references/evidence/visual_reason_passage_v1/fit.json")["arms"][
            "contextual"
        ],
    )
    ledger, blind = [], []
    selected = 0
    with TemporaryDirectory(dir=WORK) as scratch:
        tmp = Path(scratch)
        with ZipFile(WORK / "inputs.zip") as zin, ZipFile(
            tmp / "emissions.zip", "w"
        ) as zout:
            outputs = Pictures(zout)
            q = raster(zin.read(cohort["question"]))
            for source in read(WORK / "sources.json"):
                case = source["case"]
                raw = zin.read(source["member"])
                assert sha256(raw).hexdigest() == source["png"]
                image = raster(raw)
                is_wiki = case.startswith("wiki/")
                if not is_wiki:
                    picked, _ = reader.answer(image, q)
                    image = picture(picked)
                base = as_png(image)
                spell = defaultdict(set)
                for text in source["source"].split():
                    spell[word(text)].add(text)
                choices, arms = {}, {}
                for arm in ARMS:
                    pred, edits = (
                        (image, []) if arm == "copy" else models[arm].rewrite(image)
                    )
                    blob = as_png(pred)
                    path = outputs.put(case + "/" + arm + ".png", blob)
                    digest = outputs.hashes[path]
                    rid = hexkey(case + "|" + digest)[:20]
                    decoded = optical_words(raster(blob))
                    tokens = []
                    for w in decoded:
                        options = spell[w] | set(names.get(sha256(w).hexdigest(), ()))
                        if len(options) != 1:
                            raise ValueError(
                                f"Ambiguous word readback in {case}: {options}"
                            )
                        tokens.append(next(iter(options)))
                    answer = " ".join(tokens)
                    assert runs(answer) == decoded
                    choices[rid] = answer
                    arms[arm] = dict(
                        id=rid,
                        member=path,
                        png=digest,
                        edits=edits,
                        changed=blob != base,
                    )
                    assert arms[arm]["changed"] == bool(edits)
                ledger.append(dict(case=case, arms=arms))
                if not is_wiki or (arms["always"]["changed"] and selected < 64):
                    blind.append(
                        dict(
                            case=case,
                            source=source["source"],
                            head=source.get("head"),
                            choices=dict(sorted(choices.items())),
                        )
                    )
                    selected += int(is_wiki)
        write_json(tmp / "ledger.json", ledger)
        write_json(tmp / "blind.json", blind)
        for name in ["emissions.zip", "ledger.json", "blind.json"]:
            (tmp / name).replace(WORK / name)
    counts = {
        a: sum(r["arms"][a]["changed"] for r in ledger if r["case"].startswith("wiki/"))
        for a in ARMS
    }
    receipt = dict(
        files={
            f: file_hash(WORK / f)
            for f in ["emissions.zip", "ledger.json", "blind.json"]
        },
        fit=file_hash(RESULT / "fit.json"),
        sources=file_hash(RESULT / "sources.json"),
        changed=counts,
        n=cohort["wiki"],
        reviewed_wiki=selected,
        reviewed_etym=cohort["etym"],
        unique_reviewed=sum(len(q["choices"]) for q in blind),
        emissions=len(ledger) * len(ARMS),
    )
    write_json(out, receipt)
    print(
        json.dumps(
            {k: receipt[k] for k in ("changed", "n", "unique_reviewed", "emissions")},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prepare", "evaluate"])
    (prepare if parser.parse_args().task == "prepare" else evaluate)()
