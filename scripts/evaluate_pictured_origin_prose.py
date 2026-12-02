"""Run natural and changed pages through the free origin-prose inference path."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from zipfile import ZipFile, ZIP_DEFLATED
import gzip
import json
import numpy as np
import torch
from scripts.audit_lexical_clause import contains, png
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.prepare_pictured_origin_prose import (
    MODEL,
    OUT,
    WORK,
    KEYS,
    digest,
    mentions,
)
from scripts.train_dictionary_parts import write_json
from scripts.train_pictured_origin_prose import records
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import pack_page
from scripts.write_pictured_origin_prose import load


def reference(row, values):
    text = row["text"]
    for (start, end), new in sorted(
        [
            (mentions(text, v)[0].span(), n)
            for v, n in zip(row["values"][:2], values[:2])
        ],
        reverse=True,
    ):
        text = text[:start] + new + text[end:]
    return text


def main():
    receipt = OUT / "score.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    check = json.loads((OUT / "data.json").read_text())
    assert sha(WORK / "held.jsonl.gz") == check["splits"]["held"]["sha256"]
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    held = {r["head"]: r for r in records("held")}
    rows = [held[w] for w in panel["heads"]]
    questions = [rendered(t) for t in panel["queries"]]
    texts = sorted({c for r in records("train") for c in r["text"]})
    decode = {
        tile(c).tobytes(): c for c in texts
    }  # display only; physical scoring is done before transcription
    nets = {a: load(MODEL / (a + ".safetensors")) for a in ("once", "repeated")}
    alph = {
        a: [decode[c.tobytes()] for c in net.atlas.numpy()] for a, net in nets.items()
    }
    ink = lru_cache(maxsize=8192)(rendered)
    scores = defaultdict(Counter)
    samples = {}
    with ZipFile(WORK / "outputs.zip", "w", ZIP_DEFLATED) as archive, gzip.open(
        WORK / "trials.jsonl.gz", "wt"
    ) as log:
        for i, r in enumerate(rows):
            w = r["head"]
            other = next(
                v
                for v in rows[i + 1 :] + rows[:i]
                if v["family"] != r["family"]
                and all(v["values"][j] != r["values"][j] for j in (0, 1))
            )
            order = sorted(
                [j for j, v in enumerate(r["values"]) if v],
                key=lambda j: digest(w + "|" + str(j)),
            )
            keys = [ink(KEYS[j]) for j in order]
            family = defaultdict(list)
            for a, b in product(range(2), repeat=2):
                vals = r["values"].copy()
                vals[:2] = [(r, other)[a]["values"][0], (r, other)[b]["values"][1]]
                case_reference = reference(r, vals)
                expect = [case_reference, *vals[:2]]
                images = [ink(vals[j]) for j in order]
                for arm, net in nets.items():
                    for kind, q in enumerate(questions):
                        y, actions = net.write(q, keys, images)
                        stopped = actions[-1] == 0
                        match = np.array_equal(y, ink(expect[kind])) and stopped
                        mentioned = [contains(y, ink(t)) for t in vals[:2]]
                        transcript = "".join(
                            vals[order[c - net.copy_start]]
                            if c >= net.copy_start
                            else alph[arm][c - 1]
                            for c in actions
                            if c
                        )
                        if len(y):
                            assert np.array_equal(ink(transcript), y)
                        blob = png(y) if len(y) else b""
                        member = f"{i:03}/{a}{b}/{arm}/{kind}.png"
                        if blob:
                            archive.writestr(member, blob)
                        group = scores[arm + "/" + str(kind)]
                        group.update(
                            n=1,
                            stopped=int(stopped),
                            exact=int(match),
                            term=int(mentioned[0]),
                            language=int(mentioned[1]),
                            both=int(all(mentioned) and stopped),
                        )
                        if (a, b) == (0, 0):
                            group.update(original_n=1, original_exact=int(match))
                        record = dict(
                            case=i,
                            arm=arm,
                            query=kind,
                            variant=[a, b],
                            value_present=mentioned,
                            stopped=stopped,
                            exact=match,
                            output=transcript,
                            reference=expect[kind],
                            image=member if blob else None,
                            image_sha256=__import__("hashlib").sha256(blob).hexdigest()
                            if blob
                            else None,
                        )
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                        family[arm, kind].append(
                            (all(mentioned) and stopped, match, transcript)
                        )
                        if arm == "repeated" and kind == 0 and (a, b) == (0, 0):
                            roles = (
                                (["first"] if i == 0 else [])
                                + (["first-inexact"] if not match else [])
                                + (["first-exact"] if match else [])
                            )
                            if i < 12:
                                samples[f"review-{i:02}"] = dict(
                                    head=w,
                                    fields=vals,
                                    reference=expect[0],
                                    actual=transcript,
                                    stopped=stopped,
                                )
                            for role in roles:
                                if role in samples or not blob:
                                    continue
                                folder = MODEL / "examples" / role
                                folder.mkdir(parents=True, exist_ok=True)
                                pack_page(ink(w), keys, images).save(
                                    folder / "page.png"
                                )
                                (folder / "actual.png").write_bytes(blob)
                                (folder / "question.png").write_bytes(png(q))
                                (folder / "reference.png").write_bytes(
                                    png(ink(expect[0]))
                                )
                                samples[role] = dict(
                                    head=w,
                                    fields=vals,
                                    reference=expect[0],
                                    actual=transcript,
                                    member=member,
                                )
            for (arm, kind), out in family.items():
                group = scores[arm + "/" + str(kind)]
                group.update(
                    families=1,
                    families_both=int(all(t[0] for t in out)),
                    families_exact=int(all(t[1] for t in out)),
                )
                if kind == 0:
                    group["changes_for_both_facts"] += int(
                        all(
                            out[u][2] != out[v][2]
                            for u, v in ((0, 1), (2, 3), (0, 2), (1, 3))
                        )
                    )
            if (i + 1) % 60 == 0:
                print("Completed families", i + 1, flush=True)
    n = len(rows)

    def singles(arm):
        return sum(scores[arm + "/" + str(k)]["exact"] for k in (1, 2))

    passed = scores["repeated/0"]["families_both"] - scores["once/0"][
        "families_both"
    ] >= 0.2 * n and singles("repeated") >= 0.9 * singles("once")
    write_json(
        receipt,
        dict(
            counts=dict(scores),
            passed=passed,
            panel=sha(OUT / "panel.json"),
            examples=samples,
            outputs_sha256=sha(WORK / "outputs.zip"),
            trial_sha256=sha(WORK / "trials.jsonl.gz"),
        ),
    )
    for k, v in scores.items():
        print(k, v)
    print("Passed", passed)


if __name__ == "__main__":
    main()
