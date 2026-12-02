"""Evaluate unassisted visual answers, question and passage controls, and free continuations."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from ilm.visual_lm.dictionary_stream import strip
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import ARCHIVES, QUESTIONS, RESULTS, WEIGHTS, WORK
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import Writer, rendered

ARCHIVE = ARCHIVES / "dictionary_stream_answers.zip"


def public_rule(row):
    body = row["page"].split(" — " if row["lang"] == "en" else "：", 1)[1]
    if row["lang"] == "en":
        m = re.search(r"(\S+)\s*\(“([^”]+)”\)", body)
        return list(m.groups()) if m else ["", ""]
    m = re.search(r"(.)[亦省]?聲", body)
    return [body.partition("也。")[0], m[1] if m else ""]


def archive_cells(z, seen, cells):
    # The key binds shape and ink because two layouts can have the same flattened bytes.
    key = f"{len(cells)}-" + sha256(cells.tobytes()).hexdigest()
    name = "ink/" + key + ".png"
    if name not in seen:
        buf = BytesIO()
        strip(cells).save(buf, format="PNG")
        z.writestr(name, buf.getvalue())
        seen.add(name)
    return name


def evaluate():
    dest = RESULTS / "scores.json"
    if dest.exists():
        raise FileExistsError("Frozen evaluation exists")
    data = json.loads((WORK / "corpus.json").read_text())
    fit = json.loads((RESULTS / "fit.json").read_text())
    assert fit["corpus"] == sha(WORK / "corpus.json") and fit["weights"] == sha(
        WEIGHTS / "reader.safetensors"
    )
    torch.set_num_threads(3)
    writer = Writer()
    groups = {
        g: [r for r in data["qa"] if r["held"] and r["lang"] == g] for g in QUESTIONS
    }
    chars = sorted(
        set(
            "".join(r["page"] for group in groups.values() for r in group)
            + "".join(q for domain in QUESTIONS.values() for par in domain for q in par)
        )
    )
    cells = np.stack([rendered(c)[0] for c in chars])
    keys = {c: i for i, c in enumerate(chars)}
    eye = torch.cat(
        [
            writer.net.optical(torch.from_numpy(x))
            for x in np.array_split(cells, (len(cells) // 128) + 1)
        ]
    )

    def batch(strings):
        lens = torch.tensor(list(map(len, strings)))
        ids = np.zeros((len(lens), int(lens.max())), np.int64)
        for i, s in enumerate(strings):
            ids[i, : len(s)] = [keys[c] for c in s]
        return eye[ids], lens

    def predict(pages, questions):
        out = []
        boundaries = []
        for i in range(0, len(pages), 64):
            p, lengths = batch(pages[i : i + 64])
            q, query_lengths = batch(questions[i : i + 64])
            indices = writer.net.choose(
                writer.net.spans(p, lengths, q, query_lengths)
            ).tolist()
            boundaries.extend(indices)
            out.extend(
                text[a : b + 1] for text, (a, b) in zip(pages[i : i + 64], indices)
            )
        return out, boundaries

    score = {}
    records = []
    seen = set()
    clips = []
    tmp = ARCHIVE.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for g, rows in groups.items():

            def prefixes(r):
                return r["head"] + (" — " if g == "en" else "：")

            wrong = []
            byhead = defaultdict(list)
            for j, r in enumerate(rows):
                donor = rows[(j + 1) % len(rows)]
                while donor["head"] == r["head"]:
                    j += 1
                    donor = rows[(j + 1) % len(rows)]
                wrong.append(
                    (prefixes(r) + donor["page"][len(prefixes(donor)) :])[:160]
                )
            for j, r in enumerate(rows):
                byhead[r["head"]].append(j)
            panels = [
                ("entry", [r["page"] for r in rows], 0),
                ("new_question", [r["page"] for r in rows], 2),
                ("head_only", [r["head"] for r in rows], 0),
                ("exchanged_body", wrong, 0),
            ]
            pairs = {}
            score[g] = {}
            gold = [r["answers"] for r in rows]
            for mode, pages, phrasing in panels:
                readings = [
                    predict(pages, [QUESTIONS[g][k][phrasing]] * len(rows))
                    for k in range(2)
                ]
                responses = list(map(list, zip(*(text for text, _ in readings))))
                if mode == "entry":
                    original_spans = list(zip(*(bounds for _, bounds in readings)))
                pairs[mode] = responses
            pairs["exchanged_questions"] = [a[::-1] for a in pairs["entry"]]
            pairs["punctuation_rule"] = [public_rule(r) for r in rows]
            for mode, responses in pairs.items():
                # A pixel score is computed independently below for the normal-interface archive.
                hit = np.array(
                    [
                        [x == y for x, y in zip(pred, ref)]
                        for pred, ref in zip(responses, gold)
                    ]
                )
                score[g][mode] = dict(
                    n=len(rows),
                    q1=int(hit[:, 0].sum()),
                    q2=int(hit[:, 1].sum()),
                    both=int(hit.all(1).sum()),
                )
            homographs = [
                idx
                for idxs in byhead.values()
                if len({tuple(gold[i]) for i in idxs}) > 1
                for idx in idxs
            ]
            score[g]["multiple_histories"] = dict(
                n=len(homographs),
                both=sum(pairs["entry"][i] == gold[i] for i in homographs),
            )
            pixel_both = 0
            for i, r in enumerate(rows):

                def put(s):
                    return archive_cells(z, seen, cells[[keys[c] for c in s]])

                page_ink = cells[[keys[c] for c in r["page"]]]
                outputs = [
                    archive_cells(z, seen, page_ink[a : b + 1])
                    for a, b in original_spans[i]
                ]
                targets = [put(x) for x in gold[i]]
                pixel_both += outputs == targets
                records.append(
                    dict(
                        lang=g,
                        head=r["head"],
                        source_id=r["id"],
                        answers=gold[i],
                        predicted=pairs["entry"][i],
                        page=put(r["page"]),
                        questions=[put(forms[0]) for forms in QUESTIONS[g]],
                        output=outputs,
                        target=targets,
                    )
                )
            score[g]["both_exact_pixels"] = pixel_both
        z.writestr("records.json", json.dumps(records, ensure_ascii=False))
        total_exact = first = matching = 0
        for g in QUESTIONS:
            cases = [w for src, w in data["lm"][1] if src == g and len(w) >= 32][:32]
            for s in cases:
                prefix = rendered(s[:16])
                target = rendered(s[16:32])
                out = writer.write(prefix, 16)
                hit = (out == target).all(axis=(1, 2))
                first += int(hit[0])
                matching += int(hit.sum())
                total_exact += int(hit.all())
                clips.append(
                    dict(
                        lang=g,
                        prefix=archive_cells(z, seen, prefix),
                        target=archive_cells(z, seen, target),
                        output=archive_cells(z, seen, out),
                    )
                )
        z.writestr("continuations.json", json.dumps(clips))
    tmp.replace(ARCHIVE)
    passed = all(
        score[g]["entry"]["both"] / len(rows) >= 0.5
        and all(
            (score[g]["entry"]["both"] - score[g][c]["both"]) / len(rows) > 0.20
            for c in ("head_only", "exchanged_body")
        )
        for g, rows in groups.items()
    )
    lm = fit["after"]["total"]
    result = dict(
        answers=score,
        continuation=dict(
            n=len(clips), length=16, exact=total_exact, first=first, positions=matching
        ),
        reading_pass=passed,
        lm_pass=bool(lm["bits"] < lm["unigram_bits"]),
        archive=sha(ARCHIVE),
    )
    write_json(dest, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    with torch.inference_mode():
        evaluate()
