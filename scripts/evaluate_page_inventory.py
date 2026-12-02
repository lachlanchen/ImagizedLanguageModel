"""Apply frozen page writers to bilingual requests and independently varied historical evidence."""

import argparse
from functools import lru_cache
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import sqlite3
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip, read_strip
from scripts.audit_sourced_history import physical_reference
from scripts.train_page_inventory import (
    OUT,
    MODEL,
    WORK,
    DB,
    ROOT,
    KEYS,
    feature,
    rows,
    values,
    pixels,
    write_json,
    sha,
)
from scripts.train_sourced_history import STAGES, LABELS
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load


def panel_rows(replication=False):
    released = json.loads(
        (ROOT / "references/evidence/sourced_history_v1/result.json").read_text()
    )
    exclude = {r["family"] for r in released["pages"]}
    scope = json.loads(
        (ROOT / "references/evidence/scope_field_v1/result.json").read_text()
    )["pages"]
    heads = {
        h for r in scope if r["domain"] == "historical" for h in (r["head"], r["donor"])
    }
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
        exclude.update(
            f for h, f in db.execute("select headword,family from entry") if h in heads
        )
    dev = rows("development")
    train = rows("train")
    exclude.update(r["family"] for r in train)
    candidates = dev
    salt = "inventory-held|"
    complete_limit = 16
    if replication:
        exclude.update(r["family"] for r in dev)
        candidates = rows("sealed")
        salt = "inventory-replication|"
        complete_limit = 32
    counts = Counter()
    panel = []
    for r in sorted(
        candidates,
        key=lambda r: sha256((salt + r["family"] + r["entry"]).encode()).digest(),
    ):
        full = len(r["forms"]) == 3
        if r["family"] not in exclude and counts[full] < (
            complete_limit if full else 32
        ):
            counts[full] += 1
            panel.append(r)
            exclude.add(r["family"])
    assert counts[True] and counts[False] == 32
    for head, group in [("渊", dev), ("言", train)]:
        panel.append(next(r for r in group if r["head"] == head))
    return panel


def versions(i, r, peers, example):
    vals = values(r)
    order = sorted(
        (j for j, x in enumerate(vals) if x is not None),
        key=lambda j: sha256(f'{r["head"]}|key|{j}'.encode()).digest(),
    )
    yield "original", order, vals
    if example or len(r["forms"]) != 3:
        return
    for j, name in enumerate(STAGES):
        v = vals.copy()
        v[j] = None
        yield "missing-" + name, [k for k in order if k != j], v
    # Exchange only the two key images in place; the specimen columns and row positions stay fixed.
    v = vals.copy()
    v[0], v[1] = v[1], v[0]
    yield "swap-keys", [1 - k if k < 2 else k for k in order], v
    j = i % 3
    v = vals.copy()
    v[j] = next(
        t["forms"][STAGES[j]]
        for t in peers
        if t["family"] != r["family"]
        and STAGES[j] in t["forms"]
        and all(t["forms"][STAGES[j]].tobytes() != x.tobytes() for x in vals[:3])
    )
    yield "replace", order, v


def png(image):
    f = BytesIO()
    image.save(f, format="PNG")
    return f.getvalue()


def asked(qs, version, special):
    for lang, groups in qs.items():
        for kind, questions in groups.items():
            if special:
                if kind == "full" and lang == "zh":
                    yield lang, kind, 0, special
                continue
            if (
                version != "original"
                and kind != "full"
                and not (version.startswith("missing-") and kind in STAGES)
            ):
                continue
            for j, q in enumerate(questions):
                yield lang, kind, j, q


@torch.inference_mode()
def infer(net, qs, keys, vs, unique):
    """Batched questions about the same physical page. Independent PNG replays use the public single writer."""
    q = torch.from_numpy(np.stack([feature(c) for c in qs]))
    b = len(qs)

    def encoded(cells):
        return torch.from_numpy(np.stack([feature(x) for x in cells]))[None].expand(
            b, -1, -1
        )

    mem, _ = net.encode(
        q, encoded(keys), encoded(vs), torch.ones((b, len(vs)), dtype=torch.bool)
    )
    last = torch.full((b, 1), net.start)
    state = None
    done = torch.zeros(b, dtype=torch.bool)
    used = torch.zeros((b, len(vs)), dtype=torch.bool)
    paths = []
    for _ in range(140):
        logits, state = net.decode(mem, last, state)
        if unique:
            logits[:, 0, net.copy_start :].masked_fill_(used, -torch.inf)
        last = logits.argmax(-1)
        actions = last[:, 0]
        paths.append(actions.tolist())
        is_copy = actions >= net.copy_start
        used[is_copy, actions[is_copy] - net.copy_start] = True
        done |= actions == 0
        if done.all():
            break
    for seq in zip(*paths, strict=True):
        path = list(seq[: seq.index(0) + 1] if 0 in seq else seq)
        chunks = [
            vs[a - net.copy_start]
            if a >= net.copy_start
            else net.atlas[a - 1 : a].numpy()
            for a in path
            if a
        ]
        yield (
            np.concatenate(chunks) if chunks else np.empty((0, 32, 32), np.uint8),
            path,
        )


def attributions(y, lang, forms):
    """Count stage labels immediately followed by a cell that is not that stage's exact visible value."""
    cells = [v.tobytes() for v in y]
    wrong = 0
    for stage, name in zip(STAGES, LABELS[0 if lang == "en" else 1]):
        pref = [v.tobytes() for v in pixels(name)]
        source = forms.get(stage)
        for j in range(len(cells) - len(pref)):
            if cells[j : j + len(pref)] == pref:
                wrong += int(
                    source is None or cells[j + len(pref)] != source[0].tobytes()
                )
    return wrong


@lru_cache(128)
def question_png(text):
    return png(strip(pixels(text)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replication",
        action="store_true",
        help="Evaluate the separately reserved families",
    )
    replication = parser.parse_args().replication
    panel_name = "replication" if replication else "development"
    work = WORK / panel_name
    work.mkdir(parents=True, exist_ok=True)
    dest = OUT / (panel_name + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    fit = json.loads((OUT / "fit.json").read_text())
    old = ROOT / "models/sourced_history/repeated.safetensors"
    weights = {
        "prior": old,
        "no-repeat": old,
        "matched": MODEL / "matched.safetensors",
        "inventory": MODEL / "inventory.safetensors",
    }
    for arm in ("matched", "inventory"):
        assert sha(weights[arm]) == fit["arms"][arm]["checkpoint"]
    nets = {a: load(w) for a, w in weights.items()}
    qs = json.loads((OUT / "questions.json").read_text())
    panel = panel_rows(replication)
    prior = json.loads(
        (ROOT / "references/evidence/sourced_history_v1/result.json").read_text()
    )["examples"]
    special = {"言": prior["yan"]["question"], "渊": prior["zh-miss"]["question"]}
    stats, paired = defaultdict(Counter), defaultdict(dict)
    examples, used, manifest = {}, set(), []
    total = 0
    with ZipFile(work / "streams.zip", "w", ZIP_DEFLATED) as bank, gzip.open(
        work / "predictions.jsonl.gz", "wt"
    ) as log:

        def save(kind, blob):
            name = kind + "/" + sha256(blob).hexdigest() + ".png"
            if name not in used:
                bank.writestr(name, blob)
                used.add(name)
            return name

        for i, r in enumerate(panel):
            example = i >= len(panel) - 2
            manifest.append(
                dict(
                    index=i,
                    family=r["family"],
                    entry=r["entry"],
                    head=r["head"],
                    stages=r["labels"],
                    example=example,
                )
            )
            for version, order, visible in versions(i, r, panel[:-2], example):
                page = png(
                    pack_page(
                        pixels(r["head"]),
                        [pixels(KEYS[j]) for j in order],
                        [visible[j] for j in order],
                    )
                )
                pagefile = save("page", page)
                _, keys, v = read_page(BytesIO(page))
                forms = {
                    s: visible[j]
                    for j, s in enumerate(STAGES)
                    if visible[j] is not None
                }
                questions = list(
                    asked(qs, version, special.get(r["head"]) if example else None)
                )
                qink = [pixels(q) for _, _, _, q in questions]
                for arm, net in nets.items():
                    outputs = infer(net, qink, keys, v, arm == "no-repeat")
                    for (lang, kind, j, q), (y, trace) in zip(
                        questions, outputs, strict=True
                    ):
                        ref, _ = physical_reference(lang, kind, forms, r["gloss"])
                        stop = trace[-1] == 0
                        ok = bool(stop and np.array_equal(ref, y))
                        blob = png(strip(y)) if len(y) else b""
                        member = save("answer", blob) if blob else ""
                        qblob = question_png(q)
                        qfile = save("question", qblob)
                        invalid = attributions(y, lang, forms)
                        single = kind in STAGES
                        availability = (
                            ("present" if kind in forms else "absent")
                            if single
                            else "multi"
                        )
                        s = dict(
                            n=1,
                            exact=int(ok),
                            stopped=int(stop),
                            unsupported_labels=invalid,
                        )
                        if not example:
                            stats["/".join((arm, lang, kind, version))].update(s)
                            if single:
                                stats[
                                    "/".join((arm, lang, "single", availability))
                                ].update(s)
                            if len(r["forms"]) == 3 and kind == "full":
                                paired[arm, lang, i, j][version] = ok
                        rec = dict(
                            arm=arm,
                            index=i,
                            lang=lang,
                            kind=kind,
                            j=j,
                            version=version,
                            stopped=stop,
                            exact=ok,
                            unsupported_labels=invalid,
                            availability=availability,
                            page=pagefile,
                            question=qfile,
                            answer=member,
                            actions=trace,
                        )
                        log.write(json.dumps(rec) + "\n")
                        total += 1
                        if arm == "inventory":
                            tags = []
                            if example:
                                tags.append("yan" if r["head"] == "言" else "yuan")
                            if (
                                not example
                                and kind == "full"
                                and version.startswith("missing-")
                                and lang == "zh"
                            ):
                                tags.append("deletion-" + ("pass" if ok else "miss"))
                            if not example and single and lang == "en" and not ok:
                                tags.append("single-miss")
                            for tag in tags:
                                if tag in examples:
                                    continue
                                examples[tag] = dict(rec, head=r["head"], prompt=q)
                                folder = MODEL / "examples" / panel_name / tag
                                folder.mkdir(parents=True, exist_ok=True)
                                (folder / "page.png").write_bytes(page)
                                (folder / "question.png").write_bytes(qblob)
                                if blob:
                                    (folder / "answer.png").write_bytes(blob)
                                one, actions = net.write(
                                    read_strip(BytesIO(qblob)), keys, v
                                )
                                assert trace == actions and np.array_equal(y, one)
    complete = defaultdict(Counter)
    for (arm, lang, _, _), vers in paired.items():
        assert set(vers) == {
            "original",
            "swap-keys",
            "replace",
            *("missing-" + s for s in STAGES),
        }
        complete[arm + "/" + lang].update(n=1, exact=int(all(vers.values())))
    write_json(
        dest,
        dict(
            entries=manifest,
            trials=total,
            weights={a: sha(p) for a, p in weights.items()},
            stats=stats,
            complete=complete,
            examples=examples,
            archive=sha(work / "streams.zip"),
            receipts=sha(work / "predictions.jsonl.gz"),
        ),
    )
    print(complete, flush=True)


if __name__ == "__main__":
    main()
