"""Score frozen reciprocal questions on original and changed dictionary pages."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import gzip
import itertools
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.dictionary_stream import strip, read_strip
from ilm.visual_lm.scope_field import OPERATIONS, load_reader
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.etym.word_graph import WORK as GRAPH, PROMPTS
from scripts.evaluate_evidenced_origin import safe_forms
from scripts.evidenced_origin_data import MISSING
from scripts.lexical_clause_data import CLAUSES
from scripts.lexical_request_data import card_rows, PUBLIC
from scripts.prepare_pictured_origin_prose import KEYS
from scripts.train_dictionary_parts import write_json
from scripts.train_pictured_origin_prose import records
from scripts.train_scope_field import OUT, WORK, MODELS, training_rows
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_scope_field import ScopeWriter

ink = lru_cache(12000)(rendered)


def request_pairs():
    panel = json.loads((OUT / "panel.json").read_text())
    for group, lang in itertools.product(("natural", "shielded"), ("en", "zh")):
        for a, b in panel["pairs"]:
            names = panel["names"][lang]
            for n, frame in enumerate(panel[group][lang]):
                questions = [
                    frame.format(a=names[k], b=names[z]) for k, z in ((a, b), (b, a))
                ]
                yield dict(
                    id=f"{group}/{lang}/{a}-{b}/{n}",
                    group=group,
                    lang=lang,
                    domain="historical" if a in OPERATIONS[4:] else "origin",
                    target=[a, b],
                    names=[names[a], names[b]],
                    questions=questions,
                )
    for part in json.loads((PUBLIC / "scope_frames.json").read_text())["rows"]:
        a, b = ["term" if s == "ancestor" else s for s in part["relations"]]
        if a not in OPERATIONS or b not in OPERATIONS:
            continue
        hist = a in OPERATIONS[4:]
        for n, pair in enumerate(part["pairs"]):
            yield dict(
                id=f"exposed/{a}-{b}/{n}",
                group="exposed",
                lang="zh" if hist else "en",
                domain="historical" if hist else "origin",
                target=[a, b],
                questions=[pair["a"], pair["b"]],
            )


def pages():
    held = records("held")
    seen = set()
    for name in ("pictured_origin_prose", "evidenced_origin", "optical_question"):
        file = "result" if name == "optical_question" else "panel"
        seen.update(
            json.loads(
                (ROOT / f"references/evidence/{name}_v1/{file}.json").read_text()
            )["heads"]
        )
    used = {r["family"] for r in held if r["head"] in seen}
    groups = defaultdict(list)
    balance = Counter()
    for r in held:
        g = bool(r["values"][3])
        if r["family"] not in used and balance[g] < 24:
            used.add(r["family"])
            balance[g] += 1
            groups["origin"].append((r["head"], r["values"]))
    assert balance == {False: 24, True: 24}
    with np.load(GRAPH / "historic.npz") as f:
        hist = dict(zip(f["keys"], f["ink"], strict=True))
    h = card_rows("development")
    for (source, head), fields in sorted(
        h.items(), key=lambda p: sha256(("scope-field|" + p[0][1]).encode()).digest()
    ):
        if source == "hanziyuan" and all(k in fields for k in OPERATIONS[4:]):
            vals = [fields[k] for k in OPERATIONS[4:]]
            if len({hist[v].tobytes() for v in vals}) == 3:
                groups["historical"].append((head, vals))
                if len(groups["historical"]) == 48:
                    break
    assert len(groups["historical"]) == 48
    for domain, rows in groups.items():
        for i, (head, vals) in enumerate(rows):
            donor, changed = next(
                (w, v)
                for w, v in rows[i + 1 :] + rows[:i]
                if all(
                    (hist[v[j]].tobytes() != hist[vals[j]].tobytes())
                    if domain == "historical"
                    else v[j] != vals[j]
                    for j in ((0, 1, 2) if domain == "historical" else (0, 1, 3))
                )
            )
            edits = (
                changed
                if domain == "historical"
                else [changed[0], changed[1], vals[2], changed[3]]
            )
            for version, values in (("real", vals), ("edit", edits)):
                order = sorted(
                    [j for j, v in enumerate(values) if v],
                    key=lambda j: sha256(f"keys|{head}|{j}".encode()).digest(),
                )
                if domain == "historical":
                    keys = [ink(PROMPTS[OPERATIONS[j + 4]][0]) for j in order]
                    vs = [hist[values[j]][None] for j in order]
                    expected = {}
                    for j, r in enumerate(OPERATIONS[4:]):
                        pieces = CLAUSES[r].replace("{H}", head).split("{V}")
                        expected[r] = [
                            np.concatenate(
                                [ink(pieces[0]), hist[values[j]][None], ink(pieces[1])]
                            )
                        ]
                else:
                    keys = [ink(KEYS[j]) for j in order]
                    vs = [ink(values[j]) for j in order]
                    expected = {
                        r: [ink(v)]
                        for r, v in zip(
                            OPERATIONS[1:4],
                            (values[0], values[1], values[3] or MISSING),
                        )
                    }
                    expected["origin"] = [ink(s) for s in safe_forms(tuple(values))]
                yield domain, i, head, version, donor, (ink(head), keys, vs), expected


def window_bag(s):
    cells = [sha256(a.tobytes()).digest() for a in ink(s)]
    padded = [None] * 4 + cells + [None] * 4
    return Counter(tuple(padded[j : j + 9]) for j in range(len(cells)))


def png(y):
    buf = BytesIO()
    strip(y).save(buf, format="PNG")
    return buf.getvalue()


def main():
    if (OUT / "result.json").exists():
        raise FileExistsError("Completed score already exists")
    torch.set_num_threads(1)
    bank = {r[0] for r in training_rows()}
    writer = ScopeWriter()
    readers = {
        "local": load_reader(MODELS / "local.safetensors"),
        "persistent": writer.reader,
    }
    pairs = list(request_pairs())
    direct = json.loads(
        (ROOT / "references/evidence/optical_question_v1/questions.json").read_text()
    )
    prior = writer.clause
    # Canonical stage key pixels compared by the frozen, previous historical reader.
    keys = torch.stack([prior.read_images([x])[0] for x in writer.cues[4:]])
    queries = set(s for pair in pairs for s in pair["questions"])
    queries.update(
        s for lang in direct.values() for group in lang.values() for s in group
    )
    with torch.inference_mode():
        signatures = {
            s: {a: net.inspect(ink(s)) for a, net in readers.items()}
            for s in sorted(queries)
        }
        stage_choice = {
            s: 4 + int((keys @ prior.read_images([ink(s)])[0]).argmax())
            for s in sorted(queries)
        }
    prediction = {
        s: {a: int(scores[0].argmax()) for a, scores in sig.items()}
        for s, sig in signatures.items()
    }
    scopes = []
    for pair in pairs:
        a, b = pair["questions"]
        same = window_bag(a) == window_bag(b)
        if pair["group"] == "shielded":
            assert same
        if pair["group"] != "exposed":
            assert not ({a, b} & bank)
        info = dict(pair, identical_windows=same, arms={})
        for arm in readers:
            actual = [OPERATIONS[prediction[q][arm]] for q in (a, b)]
            info["arms"][arm] = dict(
                selected=actual,
                max_logit_change=float(
                    (signatures[a][arm][0] - signatures[b][arm][0]).abs().max()
                ),
            )
            if "names" in pair:
                details = []
                for j, q in enumerate((a, b)):
                    _, weights, types = signatures[q][arm]
                    spans = []
                    for term in pair["names"]:
                        left = q.index(term)
                        spans.append(slice(left, left + len(term)))
                    details.append(
                        dict(
                            requested_mass=float(weights[spans[j]].sum()),
                            excluded_mass=float(weights[spans[1 - j]].sum()),
                            type_with_supplied_span=OPERATIONS[
                                int(types[spans[j]].mean(0).argmax())
                            ],
                        )
                    )
                info["arms"][arm]["attribution"] = details
        scopes.append(info)
    counts = defaultdict(Counter)
    direct_scores = defaultdict(Counter)
    success = defaultdict(list)
    samples = {}
    corpus = []
    with ZipFile(WORK / "emissions.zip", "w", ZIP_DEFLATED) as archive, gzip.open(
        WORK / "answers.jsonl.gz", "wt"
    ) as log:
        for domain, i, head, version, donor, page, expected in pages():
            if version == "real":
                corpus.append(dict(domain=domain, head=head, donor=donor))
            records_by_op = {}
            for op in range(7):
                y, stop = writer.write_selected(page, op)
                member = ""
                if len(y):
                    member = f"{domain}/{i:03}/{version}/{op}.png"
                    archive.writestr(member, png(y))
                hits = {
                    k: bool(stop and any(np.array_equal(y, ref) for ref in refs))
                    for k, refs in expected.items()
                }
                records_by_op[op] = (member, hits)
            for pair in pairs:
                if pair["domain"] != domain:
                    continue
                arms = ["local", "persistent", "oracle"] + (
                    ["previous_clause"] if domain == "historical" else []
                )
                for arm in arms:
                    reads = []
                    for q, k in zip(pair["questions"], pair["target"]):
                        op = (
                            OPERATIONS.index(k)
                            if arm == "oracle"
                            else stage_choice[q]
                            if arm == "previous_clause"
                            else prediction[q][arm]
                        )
                        member, hits = records_by_op[op]
                        reads.append(
                            dict(
                                target=k,
                                selected=OPERATIONS[op],
                                member=member,
                                hit=hits[k],
                            )
                        )
                    key = f"{arm}/{pair['group']}/{pair['lang']}/{domain}"
                    success[key, i, pair["id"]].append(all(r["hit"] for r in reads))
                    log.write(
                        json.dumps(
                            dict(
                                arm=arm,
                                domain=domain,
                                pair=pair["id"],
                                head=head,
                                version=version,
                                reads=reads,
                            )
                        )
                        + "\n"
                    )
                    if (
                        arm == "persistent"
                        and pair["group"] == "natural"
                        and version == "real"
                    ):
                        tag = domain + (
                            "/pass" if all(r["hit"] for r in reads) else "/miss"
                        )
                        if tag not in samples and all(r["member"] for r in reads):
                            dest = MODELS / "examples" / tag
                            dest.mkdir(exist_ok=True, parents=True)
                            pack_page(*page).save(dest / "page.png")
                            for j, (q, r) in enumerate(zip(pair["questions"], reads)):
                                strip(ink(q)).save(dest / f"question-{j}.png")
                                (dest / f"answer-{j}.png").write_bytes(
                                    archive.read(r["member"])
                                )
                                replay, stopped = writer.answer(
                                    read_page(dest / "page.png"),
                                    read_strip(dest / f"question-{j}.png"),
                                )
                                assert np.array_equal(
                                    replay, read_strip(dest / f"answer-{j}.png")
                                )
                            samples[tag] = dict(
                                head=head, questions=pair["questions"], reads=reads
                            )
            if domain == "origin" and version == "real":
                for lang, group in direct.items():
                    for k, qs in group.items():
                        for q in qs:
                            for arm in readers:
                                _, hits = records_by_op[prediction[q][arm]]
                                direct_scores[arm + "/" + lang].update(
                                    n=1, hit=int(hits[k])
                                )
    for (key, _, _), hits in success.items():
        assert len(hits) == 2
        counts[key].update(n=1, hit=int(all(hits)))
    write_json(
        OUT / "result.json",
        dict(
            scores=counts,
            direct=direct_scores,
            scope=scopes,
            examples=samples,
            pages=corpus,
            archive=sha(WORK / "emissions.zip"),
            replies=sha(WORK / "answers.jsonl.gz"),
        ),
    )
    print(dict(counts), dict(direct_scores))


if __name__ == "__main__":
    main()
