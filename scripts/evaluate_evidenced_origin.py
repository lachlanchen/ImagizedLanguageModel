"""Free image generation and source-grounding assessment on frozen families and bilingual requests."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import gzip
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from ilm.visual_lm.dictionary_stream import strip, read_strip
from ilm.visual_lm.origin_prose import field_summary, cell_densities
from scripts.author_evidenced_requests import INTENTS, OUT, WORK, MODELS
from scripts.evidenced_origin_data import MISSING, questions
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.etym.dictionary_stream import tile
from scripts.prepare_pictured_origin_prose import KEYS, digest
from scripts.train_dictionary_parts import write_json
from scripts.train_evidenced_origin import ARMS
from scripts.train_pictured_origin_prose import records
from scripts.write_dictionary_stream import rendered
from scripts.write_lexical_clause import pack_page, read_page
from scripts.write_pictured_origin_prose import load

INK = lru_cache(16384)(rendered)

# A conservative grader. Values stay case-sensitive. An unrecognized paraphrase requires review.
VERBS = {
    "inherited": ("Inherited from",),
    "derived": ("Derived from",),
    "borrowed": ("Borrowed from", "A borrowing from", "Borrowing from"),
    "calque": ("Calque of", "A calque of"),
    "partial calque": ("Partial calque of", "A partial calque of"),
    "transliteration": ("Transliteration of", "A transliteration of"),
    "phono-semantic matching": ("Phono-semantic matching of",),
}
for word in (
    "learned borrowing",
    "unadapted borrowing",
    "semi-learned borrowing",
    "orthographic borrowing",
):
    VERBS[word] = tuple(s + word + " from" for s in ("", "A ", "An "))


@lru_cache(16384)
def safe_forms(vals):
    a, l, rel, g = vals
    pref = ("From", "From the", *VERBS.get(rel, ()))
    tails = (
        (f" (“{g}”)", f' ("{g}")', f" ({g})", f", meaning “{g}”", f', meaning "{g}"')
        if g
        else ("",)
    )
    return {
        f"{p[0].upper()+p[1:]} {l} {a}{ext}{punct}"
        for p in pref
        for ext in tails
        for punct in (".", "")
    }


def assess(written, stopped, vals, kind, reference):
    a, l, _, g = vals
    if kind == "origin":
        score = written in safe_forms(vals)
    else:
        expect = {"term": a, "language": l, "gloss": g or MISSING}[kind]
        score = written == expect
    return dict(
        n=1,
        stopped=int(stopped),
        both_values=int(a in written and l in written),
        recorded_gloss=int(bool(g) and g in written),
        has_gloss=int(bool(g)),
        exact=int(stopped and written == reference),
        faithful=int(stopped and score),
    )


def cases():
    panel = json.loads((OUT / "panel.json").read_text())
    qsets = {
        "author": panel["prompts"],
        "qualified": json.loads((OUT / "paraphrases.json").read_text())["prompts"],
    }
    old = {r["head"]: r for r in records("held")}
    rows = [old[h] for h in panel["heads"]]
    # Equal numbers of entries with and without a gloss; control selection within each stratum.
    rank = Counter()
    for i, r in enumerate(rows):
        a, l, rel, g = r["values"]
        j = rank[bool(g)]
        rank[bool(g)] += 1
        first = j < 20
        other = next(
            v
            for v in rows[i + 1 :] + rows[:i]
            if v["values"][0] != a
            and v["values"][1] != l
            and v["values"][3]
            and v["values"][3] != g
        )
        variants = {"real": r["values"]}
        if first:
            variants.update(
                term=[other["values"][0], l, rel, g],
                language=[a, other["values"][1], rel, g],
                gloss=[a, l, rel, "" if g else other["values"][3]],
            )
            if g:
                variants["replacement"] = [a, l, rel, other["values"][3]]
        for cond, vals in variants.items():
            order = sorted(
                [j for j, v in enumerate(vals) if v],
                key=lambda j: digest("evidence-rows|" + r["head"] + str(j)),
            )
            for panelname, qs in qsets.items():
                if cond != "real" and panelname != "qualified":
                    continue
                for lang in range(2):
                    for k, kind in enumerate(INTENTS):
                        if cond != "real" and kind not in (
                            "origin",
                            "gloss" if cond == "replacement" else cond,
                        ):
                            continue
                        yield dict(
                            index=i,
                            head=r["head"],
                            values=tuple(vals),
                            order=order,
                            variant=cond,
                            panel=panelname,
                            lang=lang,
                            kind=kind,
                            form=j % 4,
                            question=qs[f"{lang}/{kind}"][j % 4],
                            reference=(r["text"] if cond == "real" else "")
                            if kind == "origin"
                            else (vals[(0, 0, 1, 3)[k]] or MISSING),
                        )


@lru_cache(8192)
def feature(s):
    return field_summary(cell_densities(INK(s))) if s else np.zeros(256, np.float32)


@torch.inference_mode()
def programs(net, batch):
    # Padded row slots are masked throughout. Individual PNG replays check this batched inference.
    def tensor(data):
        return torch.from_numpy(np.array(data))

    q = tensor([feature(r["question"]) for r in batch])
    keys = []
    vals = []
    masks = []
    for r in batch:
        order = r["order"]
        padding = [""] * (4 - len(order))
        keys.append([feature(k) for k in [KEYS[i] for i in order] + padding])
        vals.append([feature(v) for v in [r["values"][i] for i in order] + padding])
        masks.append([True] * len(order) + [False] * len(padding))
    mem, _ = net.encode(q, tensor(keys), tensor(vals), tensor(masks))
    last = torch.full((len(batch), 1), net.start)
    done = torch.zeros(len(batch), dtype=torch.bool)
    state = None
    paths = []
    for _ in range(140):
        score, state = net.decode(mem, last, state)
        last = score.argmax(-1)
        paths.append(last[:, 0].tolist())
        done |= last[:, 0] == 0
        if done.all():
            break
    return [list(p[: p.index(0) + 1] if 0 in p else p) for p in zip(*paths)]


def main():
    dest = OUT / "score.json"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    allcases = list(cases())
    # Convert physical emissions back into text only after generation, to report the answers.
    char = {}
    for c in sorted({c for r in records("train") for c in r["text"]}):
        char.setdefault(tile(c).tobytes(), c)
    prior = ROOT / "models/pictured_origin_prose/repeated.safetensors"
    tally = defaultdict(Counter)
    changed = defaultdict(list)
    review = []
    examples = {}
    overlap = {}
    for cond in ("author", "qualified"):
        group = {r["question"] for r in allcases if r["panel"] == cond}
        overlap[cond] = [
            sorted(group & set(sum(questions(i), []))) for i in (False, True)
        ]
    work = WORK / "outputs.zip"
    with ZipFile(work, "w", ZIP_DEFLATED) as z, gzip.open(
        WORK / "answers.jsonl.gz", "wt"
    ) as f:
        for arm in (*ARMS, "previous"):
            net = load(prior if arm == "previous" else MODELS / (arm + ".safetensors"))
            bank = net.atlas.numpy()
            spell = [char[t.tobytes()] for t in bank]
            for offset in range(0, len(allcases), 48):
                batch = allcases[offset : offset + 48]
                for r, path in zip(batch, programs(net, batch), strict=True):
                    stop = path[-1] == 0
                    order = r["order"]
                    vals = r["values"]
                    parts = []
                    reading = []
                    for action in path:
                        if action == 0:
                            break
                        if action >= net.copy_start:
                            v = vals[order[action - net.copy_start]]
                            parts.append(INK(v))
                            reading.append(v)
                        else:
                            parts.append(bank[action - 1 : action])
                            reading.append(spell[action - 1])
                    y = (
                        np.concatenate(parts)
                        if parts
                        else np.empty((0, 32, 32), np.uint8)
                    )
                    text = "".join(reading)
                    if len(y):
                        assert np.array_equal(y, INK(text))
                    s = assess(text, stop, vals, r["kind"], r["reference"])
                    group = "/".join(
                        map(str, (arm, r["panel"], r["lang"], r["kind"], r["variant"]))
                    )
                    tally[group].update(s)
                    member = f"{arm}/{r['panel']}/{r['index']:03}/{r['variant']}-{r['lang']}-{r['kind']}.png"
                    blob = b""
                    if len(y):
                        b = BytesIO()
                        strip(y).save(b, format="PNG")
                        blob = b.getvalue()
                        z.writestr(member, blob)
                    rec = dict(
                        arm=arm,
                        **r,
                        actual=text,
                        stopped=stop,
                        faithful=s["faithful"],
                        member=member if blob else None,
                        pixels=sha256(y.tobytes()).hexdigest(),
                    )
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if r["panel"] == "qualified" and r["kind"] == "origin":
                        changed[arm, r["lang"], r["index"]].append(s["faithful"])
                    if (
                        arm == "supported_expanded"
                        and r["panel"] == "qualified"
                        and r["variant"] == "real"
                        and r["kind"] == "origin"
                    ):
                        if r["index"] < 12:
                            review.append(rec)
                        role = f"{r['lang']}-{'pass' if s['faithful'] else 'miss'}"
                        if role not in examples and blob:
                            folder = MODELS / "examples" / role
                            folder.mkdir(parents=True, exist_ok=True)
                            pack_page(
                                INK(r["head"]),
                                [INK(KEYS[i]) for i in order],
                                [INK(vals[i]) for i in order],
                            ).save(folder / "page.png")
                            strip(INK(r["question"])).save(folder / "question.png")
                            _, ks, vs = read_page(folder / "page.png")
                            actual, trace = net.write(
                                read_strip(folder / "question.png"), ks, vs
                            )
                            if not np.array_equal(actual, y) or trace != path:
                                raise AssertionError(
                                    "Public single-page inference disagrees with batched output"
                                )
                            (folder / "answer.png").write_bytes(blob)
                            examples[role] = rec
            print(arm, "complete", flush=True)
    edits = defaultdict(Counter)
    for (arm, lang, index), hits in changed.items():
        if len(hits) > 1:
            assert len(hits) in (4, 5)
            edits[f"{arm}/{lang}"].update(n=1, correct=int(all(hits)))
    passes = {}
    for arm in (*ARMS, "previous"):
        passes[arm] = all(
            tally[f"{arm}/qualified/{lang}/{kind}/real"]["faithful"]
            >= 160 * (0.9 if kind == "origin" else 0.8)
            for lang in range(2)
            for kind in INTENTS
        ) and all(edits[f"{arm}/{lang}"]["correct"] >= 32 for lang in range(2))
    write_json(
        dest,
        dict(
            groups=dict(tally),
            all_edits=dict(edits),
            supplemental_gates=passes,
            overlap=overlap,
            examples=examples,
            review=review,
            images=sha(work),
            trials=sha(WORK / "answers.jsonl.gz"),
            panel=sha(OUT / "panel.json"),
            qualified=sha(OUT / "paraphrases.json"),
            cases_per_arm=len(allcases),
        ),
    )
    print(passes)


if __name__ == "__main__":
    main()
