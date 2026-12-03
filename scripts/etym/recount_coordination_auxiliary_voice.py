"""Recount training decisions from raw sentences and re-read addressed native pixels."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import gzip
import json
import os
import re
import resource

from PIL import Image
from scripts.etym.audit_coordination_auxiliary_voice import OUT, RAW, pins
from scripts.etym.audit_discourse_coverage import read, require, save, sha


def attached(rows, head, kinds, enh):
    result = set()
    for w in rows:
        if enh:
            for item in w[8].split("|"):
                gov, _, role = item.partition(":")
                if gov == head and role.split(":")[0] in kinds:
                    result.add((w[0], role))
        elif w[0].isdigit() and w[6] == head and w[7].split(":")[0] in kinds:
            result.add((w[0], w[7]))
    return result


def independent(rows, pid, cid):
    words = {w[0]: w for w in rows if w[0].isdigit()}
    p, c = words[pid], words[cid]
    out = {}
    subs, aux = {"nsubj", "csubj", "expl"}, {"aux", "cop"}
    for name, kinds in (("subjects", subs), ("auxiliaries", aux)):
        for name2, enh in (("basic", False), ("enhanced", True)):
            out[f"{name2}_{name}"] = [
                sorted(attached(rows, h, kinds, enh)) for h in (pid, cid)
            ]
    S, T = out["basic_subjects"]
    E, F = out["enhanced_subjects"]
    A, B = out["basic_auxiliaries"]
    X, Y = out["enhanced_auxiliaries"]
    if not (
        len(S) == len(E) == len(F) == 1 and S == E and not T and E[0][0] == F[0][0]
    ):
        return "unknown", out
    s, r1 = S[0]
    r2 = F[0][1]
    if (
        words[s][3] not in ("NOUN", "PROPN")
        or int(s) >= int(pid)
        or {r1, r2} - {"nsubj", "nsubj:pass"}
    ):
        return "unknown", out
    out["relations"] = [r1, r2]
    if len(A) != 1 or X != A or B or (Y and Y != A):
        return "unknown", out
    a, rel = A[0]
    w = words[a]
    if not (
        int(s) < int(a) < int(pid)
        and w[3] == "AUX"
        and w[2].lower() == "be"
        and w[1].lower() in ("am", "is", "are", "was", "were")
    ):
        return "unknown", out
    span = []
    for k in words:
        node = k
        while node != s:
            z = words[node]
            if z[6] not in words:
                break
            allowed = z[7].split(":")[0] in {
                "det",
                "amod",
                "compound",
                "flat",
                "fixed",
                "nummod",
                "goeswith",
            }
            if not (
                allowed
                or z[7] == "nmod:poss"
                or (z[7] == "case" and words[z[6]][7] == "nmod:poss")
            ):
                break
            node = z[6]
        if node == s:
            span.append(int(k))
    out.update(span=span, be=int(a), subject=int(s))
    if max(span) >= int(a) or max(span) - min(span) + 1 != len(span):
        return "unknown", out
    if (
        rel == "aux:pass"
        and r1 == "nsubj:pass"
        and not {"VerbForm=Fin", "Voice=Act"}.intersection(p[5].split("|"))
    ):
        if (
            r2 == "nsubj"
            and c[4] in ("VBD", "VBP", "VBZ")
            and {"VerbForm=Fin"} <= set(c[5].split("|"))
            and "Voice=Pass" not in c[5]
            and not Y
        ):
            return "omit", out
        if (
            r2 == "nsubj:pass"
            and c[4] == "VBN"
            and not {"VerbForm=Fin", "Voice=Act"}.intersection(c[5].split("|"))
        ):
            return ("retain_passive" if Y else "compatible_passive"), out
    if (
        r1 == r2 == "nsubj"
        and rel == "aux"
        and p[4] == c[4] == "VBG"
        and "Voice=Pass" not in (p[5] + "|" + c[5])
    ):
        return ("retain_progressive" if Y else "compatible_progressive"), out
    return "unknown", out


def image_words(blob):
    with Image.open(BytesIO(blob)) as image:
        im = image.convert("L")
        width, height = im.size
        require(width % 32 == height % 32 == 0, "Native grid")
        words = []
        for y in range(0, height, 32):
            word = []
            for x in range(0, width, 32):
                block = im.crop((x, y, x + 32, y + 32))
                if block.getextrema()[0] < 255:
                    word.append(bytes(255 - i for i in block.tobytes()))
                elif word:
                    words.append(b"".join(word))
                    word = []
            if word:
                words.append(b"".join(word))
        return words


def check_images(stage, spec, ws):
    from ilm.visual_lm.natural_reason import picture
    from scripts.etym.prepare_clause_splice import render
    from scripts.read_event_arguments import ink_png

    src = [render(w[1]) for w in ws if w[0].isdigit()]
    full = ink_png(picture(src))
    source_pixels = image_words(full)
    require(
        sha256(full).hexdigest() == spec["full_source_png_sha256"]
        and source_pixels == src,
        "Whole source replay",
    )
    images = {}
    for kind, info in spec["files"].items():
        blob = (OUT / info["file"]).read_bytes()
        require(
            sha256(blob).hexdigest() == info["sha256"]
            and image_words(blob) == [src[i - 1] for i in info["source_ids"]],
            "Specimen image cells differ",
        )
        images[kind] = info["sha256"]
    extra = None
    if spec.get("reason") == "separate_second_auxiliary_or_copula":
        # Post-count illustration on the registered near miss: retain the second verb's own modal.
        tail = sorted(int(i) for i, r in spec["basic_auxiliaries"][1]) + [
            spec["second"]
        ]
        indices = spec["span"] + tail
        blob = ink_png(picture([source_pixels[i - 1] for i in indices]))
        require(
            image_words(blob) == [src[i - 1] for i in indices]
            and spec["be"] not in indices,
            "Earlier BE omitted",
        )
        name = "near-subject-own-aux.png"
        (stage / name).write_bytes(blob)
        extra = dict(
            file=name,
            ids=indices,
            sha256=sha256(blob).hexdigest(),
            forms=[ws_by_id(ws, i)[1] for i in indices],
        )
    return dict(
        corpus=spec["corpus"],
        sent_id=spec["sent_id"],
        second=spec["second"],
        images=images,
        own_auxiliary_copy=extra,
    )


def ws_by_id(ws, i):
    return next(w for w in ws if w[0] == str(i))


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    start = monotonic()
    result = read(OUT / "counts.json")
    sources = pins()
    require(
        result["sources"] == sources
        and sha(OUT / "training.jsonl.gz") == result["ledger_sha256"]
        and sha(OUT / "examples.json") == result["examples_sha256"],
        "Input seal mismatch",
    )

    def key(r):
        return r["corpus"], r["sent_id"], int(r["second"])

    specs = {key(r): r for r in read(OUT / "examples.json")}
    actions = defaultdict(Counter)
    matrix = Counter()
    transitions = []
    witnesses = []
    denominators = Counter()
    with TemporaryDirectory(dir=OUT.parent) as td, gzip.open(
        OUT / "training.jsonl.gz"
    ) as f:
        stage = Path(td)
        ledger = iter(map(json.loads, f))
        for corpus, info in sources.items():
            raw = (RAW / corpus / info["train"]).read_bytes()
            for block in re.finditer(rb"(?m)(?:^[^\r\n]+(?:\r?\n|$))+", raw):
                lines = block.group().decode().splitlines()
                meta = dict(
                    line[2:].split(" = ", 1)
                    for line in lines
                    if line.startswith("# ") and " = " in line
                )
                if "newdoc id" in meta:
                    doc = meta["newdoc id"]
                sid = meta["sent_id"]
                ws = [x.split("\t") for x in lines if re.match(r"^\d+(?:\.\d+)?\t", x)]
                verbs = {w[0] for w in ws if w[0].isdigit() and w[3] == "VERB"}
                for c in ws:
                    if not (
                        c[0] in verbs
                        and c[6] in verbs
                        and c[7].partition(":")[0] == "conj"
                        and int(c[0]) > int(c[6])
                    ):
                        continue
                    r = next(ledger)
                    address = (corpus, sid, int(c[0]))
                    require(
                        address == key(r)
                        and r["document"] == doc
                        and r["first"] == int(c[6])
                        and r["offset"] == block.start()
                        and r["length"] == len(block.group())
                        and r["block_sha256"] == sha256(block.group()).hexdigest(),
                        "Wrong raw locator",
                    )
                    action, e = independent(ws, c[6], c[0])
                    require(
                        action == r["action"]
                        and all(
                            json.loads(json.dumps(v)) == r[k] for k, v in e.items()
                        ),
                        "Raw decision disagreement",
                    )
                    actions[corpus][action] += 1
                    denominators[corpus] += 1
                    if "relations" in e:
                        matrix[" / ".join(e["relations"])] += 1
                    if e.get("relations") == ["nsubj:pass", "nsubj"]:
                        transitions.append(
                            dict(
                                corpus=corpus,
                                document=doc,
                                sent_id=sid,
                                first=c[6],
                                second=c[0],
                                first_aux=r["first_aux_forms"],
                                second_aux=[
                                    [i, ws_by_id(ws, i)[1], rel]
                                    for i, rel in r["basic_auxiliaries"][1]
                                ],
                                first_tag=ws_by_id(ws, c[6])[4],
                                second_tag=c[4],
                                second_features=c[5],
                                reason=r.get("reason", action),
                            )
                        )
                    if address in specs:
                        witnesses.append(check_images(stage, specs[address], ws))
        require(
            next(ledger, None) is None and len(witnesses) == len(specs),
            "Incomplete recount",
        )
        for corpus, cts in actions.items():
            require(
                cts == Counter(result["counts"][corpus]["actions"]),
                "Aggregate mismatch",
            )
        require(
            matrix == result["counts"]["all"]["shared_subject_relations"],
            "Relation matrix mismatch",
        )
        save(
            stage / "recount.json",
            dict(
                candidates=denominators,
                actions=actions,
                relation_matrix=matrix,
                passive_to_plain=transitions,
                image_checks=witnesses,
                counts_sha256=sha(OUT / "counts.json"),
                code_sha256=sha(Path(__file__)),
                affinity=sorted(os.sched_getaffinity(0)),
                seconds=monotonic() - start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
            ),
        )
        receipt = OUT / "recount.json"
        if receipt.exists():
            fresh, stored = read(stage / receipt.name), read(receipt)
            for field in ("seconds", "peak_rss_bytes", "affinity"):
                fresh.pop(field)
                stored.pop(field)
            require(fresh == stored, "Recount differs from published result")
            for p in stage.glob("*.png"):
                require(sha(p) == sha(OUT / p.name), "Supplemental copy differs")
        else:
            for p in stage.glob("*.png"):
                if (OUT / p.name).exists():
                    require(sha(p) == sha(OUT / p.name), "Supplemental copy differs")
                else:
                    p.replace(OUT / p.name)
            (stage / receipt.name).replace(receipt)


if __name__ == "__main__":
    main()
