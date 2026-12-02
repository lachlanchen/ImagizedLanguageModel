"""Read the frozen independent requests on held, changed and previously unused pictured entries."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import re
import numpy as np
from safetensors.torch import load_file
import torch
from ilm.visual_lm.glyph_request_memory import RequestMemory
from ilm.visual_lm.lexical_request import OpticalRequestEncoder
from scripts.etym.dictionary_parts import CORPUS, coverage, read_json, sha
from scripts.etym.word_graph import PROMPTS, WORK, h, norm
from scripts.lexical_request_data import (
    PUBLIC,
    NAMES,
    RESULT,
    WEIGHTS,
    PRIVATE,
    card_rows,
)
from scripts.train_dictionary_parts import write_json
from scripts.train_lexical_request import ImageStrings
from scripts.write_dictionary_stream import rendered
from scripts.write_word_graph import GraphWriter


def fresh_cards():
    used = set()
    old = json.loads((WORK / "corpus.json").read_text())["triples"]
    for r in old:
        used.add(norm(r["head"]))
        if r["rel"] in ("ancestor", "root", "base", "next"):
            used.add(norm(r["target"]).strip("-"))
    with (CORPUS / "en/languages.tsv").open() as f:
        langs = {r["code"]: r["name"] for r in csv.DictReader(f, delimiter="\t")}
    shapes = coverage(0, False)
    sets = defaultdict(set)
    related = defaultdict(set)
    for r in read_json(CORPUS / "en/words.jsonl.gz"):
        w = r["word"]
        if w in used or not re.fullmatch("[a-z]{2,24}", w):
            continue
        related[w].update(
            norm(m["form"]).strip("-")
            for m in r.get("morphemes", [])
            if m.get("kind") in ("base", "root") and m.get("form")
        )
        a = r.get("ancestry", [])
        if not a or not a[0].get("term") or a[0].get("lang") not in langs:
            continue
        t = a[0]["term"]
        language = langs[a[0]["lang"]]
        if len(t) > 64 or any(
            ord(c) not in shapes or not c.isprintable() for c in t + language
        ):
            continue
        sets[w].add((t, language))
        related[w].add(norm(t))
    selected = {}
    reserved = set(used)
    for w in sorted(sets, key=lambda word: h("lex-transfer-independent|" + word)):
        if len(sets[w]) != 1 or w in reserved or related[w] & reserved:
            continue
        t, language = next(iter(sets[w]))
        if norm(t) in {w, norm(language)}:
            continue
        selected["fresh", w] = {"ancestor": t, "language": language}
        reserved.update(related[w] | {w})
        if len(selected) == 240:
            break
    return selected


@torch.inference_mode()
def predictors(texts):
    keys = [PROMPTS[k][0] for k in NAMES]
    imgs = ImageStrings(keys + texts, "cpu")

    def encoded(net, strings):
        ids = torch.tensor([imgs.index[t] for t in strings])
        return torch.cat([imgs.encode(net, b) for b in ids.split(64)])

    out = {}
    for arm in ("direct", "paired"):
        net = OpticalRequestEncoder().eval()
        net.load_state_dict(load_file(str(WEIGHTS / (arm + ".safetensors"))))
        out[arm] = (encoded(net, texts) @ encoded(net, keys).T).numpy()
    writer = GraphWriter()

    def links(strips):
        return writer.graph.relation(
            torch.cat([writer.encode(rendered(t)) for t in strips])
        )

    out["linked"] = (links(texts) @ links(keys).T).numpy()
    train = json.loads((PRIVATE / "training.json").read_text())
    for arm in ("equal", "expanded"):
        bank = [
            list(PROMPTS[k][:3])
            if arm == "equal"
            else sorted(
                {r["direct"] for r in train if r["target"] == k} | set(PROMPTS[k][:3])
            )
            for k in NAMES
        ]
        longest = max(map(len, bank))
        # Repeating an exemplar preserves the per-relation document frequency and maximum.
        memory = RequestMemory(
            [
                [rendered(t) for t in group + [group[-1]] * (longest - len(group))]
                for group in bank
            ]
        )
        out[arm] = np.stack(
            [memory.scores(rendered(t)).mean(-1).max(-1) for t in texts]
        )
    return out


def main():
    dest = RESULT / "score.json"
    if dest.exists():
        raise FileExistsError("Independent score frozen")
    torch.set_num_threads(2)
    independent = json.loads((PUBLIC / "independent_questions.json").read_text())
    scope = json.loads((PUBLIC / "scope_frames.json").read_text())
    groups = independent["rows"] + scope["rows"]
    texts = sorted({t for r in groups for pair in r["pairs"] for t in pair.values()})
    trained = json.loads((PRIVATE / "training.json").read_text())
    overlap = {
        arm: sorted(set(texts) & {r[arm] for r in trained})
        for arm in ("direct", "paired")
    }
    lookup = {t: i for i, t in enumerate(texts)}
    scores = predictors(texts)
    held = card_rows("development")
    fresh = fresh_cards()
    held.update(fresh)
    write_json(PRIVATE / "fresh-cards.json", {w: v for (src, w), v in fresh.items()})
    with np.load(WORK / "historic.npz") as f:
        historical = dict(zip(f["keys"], f["ink"]))

    @lru_cache(None)
    def physical(t):
        x = historical[t] if t.startswith("@ink/") else rendered(t)
        return hashlib.sha256(x.tobytes()).hexdigest()

    stats = defaultdict(Counter)
    samples = []
    with gzip.open(PRIVATE / "predictions.jsonl.gz", "wt") as fp:
        for group in groups:
            a, b = group["relations"]
            p = group["panel"]
            # Rotation is separate within a source so every wording occurs on fresh heads.
            for src in ("graph", "hanziyuan", "wiktionary", "fresh"):
                cases = []
                for (s, w), entry in held.items():
                    if (
                        s != src
                        or a not in entry
                        or b not in entry
                        or physical(entry[a]) == physical(entry[b])
                    ):
                        continue
                    keys = sorted(
                        entry, key=lambda k: h("page-rows|" + s + "|" + w + "|" + k)
                    )
                    cases.append((w, keys, entry))
                cases.sort(key=lambda v: h("held-cards|" + v[0]))
                for i, (w, keys, entry) in enumerate(cases):
                    form = i % 6
                    query = group["pairs"][form]
                    ask = [query["a"], query["b"]]
                    alt = next(
                        (
                            cases[(i + j) % len(cases)]
                            for j in range(1, len(cases))
                            if all(
                                physical(cases[(i + j) % len(cases)][2][k])
                                != physical(entry[k])
                                for k in (a, b)
                            )
                        ),
                        None,
                    )
                    for arm, score in scores.items():

                        def answer(fields, values):
                            options = [NAMES.index(k) for k in fields]
                            return [
                                values[fields[int(score[lookup[t], options].argmax())]]
                                for t in ask
                            ]

                        choices = answer(keys, entry)
                        target = [entry[a], entry[b]]
                        matches = [
                            physical(x) == physical(y) for x, y in zip(choices, target)
                        ]
                        metrics = dict(
                            n=1,
                            both=int(all(matches)),
                            correct=sum(matches),
                            same=int(physical(choices[0]) == physical(choices[1])),
                            swappable=int(alt is not None),
                        )
                        if alt:
                            other = answer(alt[1], alt[2])
                            donor = [alt[2][a], alt[2][b]]
                            dgood = all(
                                physical(x) == physical(y) for x, y in zip(other, donor)
                            )
                            metrics.update(
                                both_pages=int(all(matches) and dgood),
                                donor_correct=int(dgood),
                            )
                        for suffix in (
                            "all",
                            src,
                            a + "/" + b,
                            f"{a}/{b}/form{form+1}",
                        ):
                            stats[f"{p}/{arm}/{suffix}"].update(metrics)
                        if p == "scope" and (
                            form
                            in ((0, 1) if a in ("ancestor", "root") else (0, 1, 2, 4))
                        ):
                            stats[f"{p}/{arm}/strict"].update(metrics)
                        record = dict(
                            panel=p,
                            source=src,
                            word=w,
                            arm=arm,
                            form=form,
                            ask=ask,
                            keys=keys,
                            relations=[a, b],
                            target=target,
                            returned=choices,
                            donor=alt[0] if alt else None,
                            donor_returned=other if alt else None,
                            match=matches,
                        )
                        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if (
                            src == "fresh"
                            and i == 0
                            and arm in ("direct", "paired", "expanded")
                        ):
                            samples.append(record)

    def frac(p, arm):
        z = stats[f"{p}/{arm}/all"]
        return z["both"] / z["n"]

    passed = (
        all(
            frac(p, "paired") > max(frac(p, k) for k in ("equal", "expanded"))
            for p in ("direct", "contrast")
        )
        and frac("contrast", "paired") - frac("contrast", "direct") >= 0.1
    )
    write_json(
        RESULT / "score.json",
        dict(
            groups=dict(stats),
            distinct_questions=len(texts),
            exact_training_wording_overlap=overlap,
            public_examples=samples,
            passed=passed,
            archive=sha(PRIVATE / "predictions.jsonl.gz"),
            fresh=len(fresh),
        ),
    )
    print("Passed", passed)
    for key, v in stats.items():
        if key.endswith("/all"):
            print(key, v)


if __name__ == "__main__":
    main()
