"""Test free whole-entry writing against real specimen pixels on original and altered pages."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.dictionary_stream import strip, read_strip
from scripts.train_sourced_history import (
    MODEL,
    OUT,
    WORK,
    STAGES,
    KEYS,
    TYPES,
    PROMPTS,
    rows,
    pixels,
    values,
    target,
)
from scripts.train_dictionary_parts import write_json
from scripts.etym.dictionary_parts import sha
from scripts.write_pictured_origin_prose import load
from scripts.write_lexical_clause import pack_page, read_page


def member_blob(im):
    f = BytesIO()
    im.save(f, format="PNG")
    return f.getvalue()


def prepare_pages(train, dev):
    old = {r["family"] for r in train}
    assert not old.intersection(r["family"] for r in dev)
    used = set()
    panel = []
    count = Counter()
    for r in sorted(
        dev,
        key=lambda r: sha256(
            ("sourced-history|" + r["family"] + r["entry"]).encode()
        ).digest(),
    ):
        g = len(r["forms"]) == 3
        if r["family"] not in used and count[g] < 32:
            count[g] += 1
            panel.append(r)
            used.add(r["family"])
    assert count == {True: 32, False: 32}
    return panel


def page(head, vals):
    ids = sorted(
        [j for j, v in enumerate(vals) if v is not None],
        key=lambda j: sha256(f"{head}|key|{j}".encode()).digest(),
    )
    return pack_page(
        pixels(head), [pixels(KEYS[j]) for j in ids], [vals[j] for j in ids]
    )


def reference_parts(lang, k, vals):
    mask = sum(1 << j for j, v in enumerate(vals) if v is not None)
    chunks = target(lang, k, mask)
    return np.concatenate(
        [vals[obj] if isinstance(obj, int) else pixels(obj) for obj in chunks]
    )


def has(y, section):
    return any(
        np.array_equal(y[i : i + len(section)], section)
        for i in range(len(y) - len(section) + 1)
    )


def main():
    dest = OUT / "result.json"
    if dest.exists():
        raise FileExistsError("Held score already exists")
    torch.set_num_threads(1)
    train = rows("train")
    panel = prepare_pages(train, rows("development"))
    train_ink = {v.tobytes() for r in train for v in r["forms"].values()}
    novel = sum(
        v.tobytes() not in train_ink for r in panel for v in r["forms"].values()
    )
    writers = {a: load(MODEL / (a + ".safetensors")) for a in ("once", "repeated")}
    fresh = json.loads((OUT / "questions.json").read_text())
    assert {s for d in fresh.values() for qs in d.values() for s in qs}.isdisjoint(
        s for d in PROMPTS.values() for qs in d for s in qs
    )
    stats = defaultdict(Counter)
    edited = defaultdict(list)
    examples = {}
    yan = next(r for r in train if r["head"] == "言")
    members = []
    with ZipFile(WORK / "outputs.zip", "w", ZIP_DEFLATED) as z, gzip.open(
        WORK / "answers.jsonl.gz", "wt"
    ) as log:
        for i, r in enumerate(panel + [yan]):
            head = r["head"]
            vals = values(r)
            versions = {"original": vals}
            is_yan = i == len(panel)
            if not is_yan:
                members.append(
                    dict(
                        head=head,
                        entry=r["entry"],
                        family=r["family"],
                        stages=r["labels"],
                        meaning=bool(r["gloss"]),
                    )
                )
            if not is_yan and len(r["forms"]) == 3:
                stage = i % 3
                altered = next(
                    t
                    for t in panel
                    if t["family"] != r["family"]
                    and STAGES[stage] in t["forms"]
                    and all(
                        not np.array_equal(v, t["forms"][STAGES[stage]])
                        for v in vals[:3]
                    )
                )
                minus = vals.copy()
                minus[stage] = None
                exchange = vals.copy()
                exchange[stage] = altered["forms"][STAGES[stage]]
                versions.update(remove=minus, replace=exchange)
            for version, visible in versions.items():
                destpage = WORK / "evaluation-page.png"
                page(head, visible).save(destpage)
                _, keys, vs = read_page(destpage)
                for lang_id, lang in enumerate(("en", "zh")):
                    for k, kind in enumerate(TYPES):
                        if (
                            version != "original"
                            and k != 0
                            or is_yan
                            and (k != 0 or lang != "zh")
                        ):
                            continue
                        test = [("new", j, q) for j, q in enumerate(fresh[lang][kind])]
                        if version == "original":
                            test += [("known", 0, PROMPTS[lang][k][0])]
                        if is_yan:
                            test = [
                                (
                                    "owner",
                                    0,
                                    "請說明「言」的演變，並依次展示甲骨文、金文和小篆。",
                                )
                            ]
                        ref = reference_parts(lang_id, k, visible)
                        for bank, j, q in test:
                            for arm, net in writers.items():
                                y, actions = net.write(pixels(q), keys, vs)
                                stop = actions[-1] == 0
                                exact = bool(stop and np.array_equal(y, ref))
                                stages = []
                                for glyph in y:
                                    for idx, source in enumerate(visible[:3]):
                                        if source is not None and np.array_equal(
                                            glyph, source[0]
                                        ):
                                            stages.append(STAGES[idx])
                                member = (
                                    f"{i:03}/{version}/{lang}-{kind}-{bank}-{j}-{arm}.png"
                                    if len(y)
                                    else ""
                                )
                                if member:
                                    z.writestr(member, member_blob(strip(y)))
                                wanted = [
                                    s
                                    for s in STAGES
                                    if visible[STAGES.index(s)] is not None
                                ]
                                if k == 2:
                                    wanted = wanted[::-1]
                                if k >= 3:
                                    wanted = [s for s in wanted if s == STAGES[k - 3]]
                                note_present = visible[3] is not None and has(
                                    y, visible[3]
                                )
                                record = dict(
                                    index=i,
                                    head=head,
                                    version=version,
                                    lang=lang,
                                    kind=kind,
                                    bank=bank,
                                    j=j,
                                    arm=arm,
                                    question=q,
                                    member=member,
                                    exact=exact,
                                    stopped=stop,
                                    cells=len(y),
                                    stages=stages,
                                    requested=wanted,
                                    note_present=note_present,
                                    has_note=visible[3] is not None,
                                    sha256=sha256(y.tobytes()).hexdigest(),
                                )
                                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                                if not is_yan:
                                    group = stats[
                                        "/".join((arm, bank, lang, kind, version))
                                    ]
                                    group.update(
                                        n=1,
                                        exact=int(exact),
                                        stopped=int(stop),
                                        sequence=int(stop and stages == wanted),
                                        meaning=int(note_present),
                                        source_note=int(visible[3] is not None),
                                    )
                                    if (
                                        len(r["forms"]) == 3
                                        and k == 0
                                        and bank == "new"
                                    ):
                                        edited[arm, lang, i, j].append(exact)
                                if (
                                    arm == "repeated"
                                    and version == "original"
                                    and k == 0
                                    and bank != "known"
                                ):
                                    tag = (
                                        "yan"
                                        if is_yan
                                        else f"{lang}-" + ("pass" if exact else "miss")
                                    )
                                    if tag not in examples:
                                        examples[tag] = record
                                        d = MODEL / "examples" / tag
                                        d.mkdir(exist_ok=True, parents=True)
                                        (d / "page.png").write_bytes(
                                            destpage.read_bytes()
                                        )
                                        (d / "question.png").write_bytes(
                                            member_blob(strip(pixels(q)))
                                        )
                                        if member:
                                            (d / "answer.png").write_bytes(
                                                z.read(member)
                                            )
                                        if is_yan:
                                            examples[tag]["source_specimens"] = r[
                                                "labels"
                                            ]
                                            examples[tag]["source_note"] = r["gloss"]
    complete = defaultdict(Counter)
    for (arm, lang, i, j), ok in edited.items():
        assert len(ok) == 3
        complete[arm + "/" + lang].update(n=1, exact=int(all(ok)))
    write_json(
        dest,
        dict(
            stats=stats,
            edits=complete,
            pages=members,
            novel_to_train=novel,
            specimens=sum(len(r["forms"]) for r in panel),
            examples=examples,
            archive=sha(WORK / "outputs.zip"),
            trials_sha256=sha(WORK / "answers.jsonl.gz"),
        ),
    )
    print(complete, flush=True)


if __name__ == "__main__":
    main()
