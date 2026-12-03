"""Join frozen top-cue word images to complete words in answers and attached senses."""

import argparse
from collections import Counter
from itertools import product
import gzip
import json
from pathlib import Path

from scripts.assess_visual_usage import read_pixels, hashfile, require, save
from scripts.etym import (
    audit_kaikki_translation_cues as source,
    prepare_kaikki_chinese_senses as data,
)


ROOT = data.ROOT
E = ROOT / "references/evidence"
GEN = E / "visual_cue_writer"
OLD = E / "visual_usage_writer"
JOIN = E / "visual_cue_assessment"
OUT = E / "visual_cue_word_trace"
OLD_SHA = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
MODELS = {"true_cue": "genuine", "swapped_cue": "exchanged"}
ARMS = (*MODELS, "exchanged")


def read(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    require(hashfile(path) == digest, f"Hash mismatch {path}")


def panel(dir, expected):
    verify(dir / "freeze.json", expected)
    seal = read(dir / "freeze.json")
    for name, h in seal["files"].items():
        verify(dir / name, h)
    for name, h in seal["bindings"].items():
        require(
            "test.references" not in name and "test.sources" not in name,
            "Unexpected test binding",
        )
        verify(ROOT / name, h)
    return read(dir / "emissions.json")["cases"], read_pixels(dir / "pixels.zip"), seal


def words(seq, alpha, ended=True):
    complete = set()
    last = None
    start = None
    for pos in range(len(seq) + 1):
        if pos < len(seq) and seq[pos] in alpha:
            if start is None:
                start = pos
        elif start is not None:
            word = tuple(seq[start:pos])
            if pos == len(seq) and not ended:
                last = word
            else:
                complete.add(word)
            start = None
    return complete, last


def matches(word, emitted, stop, own, mate, alpha):
    observed, tail = words(emitted, alpha, stop == "eos")
    out = word in observed
    return dict(
        emitted=out,
        unwitnessed_cap=not out and tail == word,
        own=word in own,
        mate=word in mate,
    )


def summarize(rows):
    result = {}
    for arm in ARMS:
        items = [r[arm] for r in rows]
        joint = Counter((x["emitted"], x["own"], x["mate"]) for x in items)
        by_head = {}
        for r in rows:
            by_head.setdefault(r["head_id"], []).append(r[arm])
        result[arm] = dict(
            examples=len(items),
            heads=len(by_head),
            emitted=sum(x["emitted"] for x in items),
            own=sum(x["own"] for x in items),
            mate=sum(x["mate"] for x in items),
            common=sum(x["common"] for x in items),
            stoplisted=sum(x["stoplisted"] is True for x in items),
            unknown_stoplist=sum(x["stoplisted"] is None for x in items),
            unwitnessed_cap=sum(x["unwitnessed_cap"] for x in items),
            both_attachments=sum(x["own"] and x["mate"] for x in items),
            changed_word_heads=sum(
                v[0]["word"] != v[1]["word"] for v in by_head.values()
            ),
            both_exclusive_heads=sum(
                all(x["own"] and not x["mate"] for x in v) for v in by_head.values()
            ),
            distinct_cues=len({tuple(x["word"]) for x in items}),
            joint=[
                dict(emitted=e, own=o, mate=m, count=joint[e, o, m])
                for e, o, m in product((False, True), repeat=3)
            ],
        )
    measures = dict(
        own=lambda x: x["own"],
        emitted=lambda x: x["emitted"],
        own_exclusive=lambda x: x["own"] and not x["mate"],
        own_and_emitted=lambda x: x["own"] and x["emitted"],
        own_exclusive_emitted=lambda x: x["own"] and not x["mate"] and x["emitted"],
    )
    transitions = {}
    for foil in ("swapped_cue", "exchanged"):
        transitions[foil] = {}
        for name, fn in measures.items():
            tally = Counter((fn(r["true_cue"]), fn(r[foil])) for r in rows)
            transitions[foil][name] = dict(
                genuine_only=tally[True, False],
                comparison_only=tally[False, True],
                both=tally[True, True],
                neither=tally[False, False],
            )
    return dict(arms=result, transitions=transitions)


def run(freeze_sha, joined_sha):
    cases, pixels, seal = panel(GEN, freeze_sha)
    old, original, _ = panel(OLD, OLD_SHA)
    verify(JOIN / "exact.jsonl.gz", joined_sha)
    index = read(JOIN / "exact.json")
    require(
        index["ledger_sha256"] == joined_sha and index["freeze"] == freeze_sha,
        "Wrong attachment join",
    )
    with gzip.open(JOIN / "exact.jsonl.gz") as f:
        attached = [json.loads(b) for b in f]
    require(len(cases) == len(old) == len(attached) == 204, "Incomplete panel")
    vocab = {}
    for arm, dirname in MODELS.items():
        directory = ROOT / "models/visual_cue_writer" / dirname
        file = directory / "cue_words.json"
        verify(file, read(directory / "fit.json")["files"][file.name])
        require(
            str(file.relative_to(ROOT)) in seal["bindings"],
            "Missing terminal word-inventory binding",
        )
        vocab[arm] = [tuple(w) for w in read(file)]
    readings = data.readings()
    alpha = {k for k, v in readings.items() if any(c.isalpha() for c in v)}
    unique = {tuple(r["gloss"]) for r in data.train()}
    df = Counter(w for g in unique for w in words(g, alpha)[0])
    stops = source.stops()
    ledger = []
    for c, original_case, ref in zip(cases, old, attached, strict=True):
        require(
            c["id"] == original_case["id"] == ref["id"]
            and c["head"] == original_case["head"],
            "Changed source head",
        )
        examples = c["examples"]
        require(len(examples) == len(ref["examples"]) == 2, "Incomplete pair")
        refs = []
        for j, (q, a, oq) in enumerate(
            zip(examples, ref["examples"], original_case["examples"], strict=True)
        ):
            require(
                q["id"] == a["id"] == oq["id"] and q["png"] == oq["png"],
                "Changed example",
            )
            t = a["target"]
            candidate = original_case["candidates"][t]
            refs.append((candidate["png"], words(original[candidate["png"]], alpha)[0]))
        require(refs[0][0] != refs[1][0], "Repeated attached definitions")
        for j, q in enumerate(examples):
            other = examples[1 - j]
            row = dict(
                head_id=c["id"],
                id=q["id"],
                target_png=refs[j][0],
                mate_target_png=refs[1 - j][0],
            )
            for arm in ARMS:
                name = "true_cue" if arm == "exchanged" else arm
                donor = other if arm == "exchanged" else q
                trace = donor["cue_traces"][name]
                word = tuple(trace["cue_word"])
                require(
                    vocab[name][trace["cue_index"]] == word
                    and all(k in alpha for k in word),
                    "Inconsistent cue trace",
                )
                f = q["arms"][arm]
                if arm == "exchanged":
                    require(
                        f["donor_id"] == other["id"]
                        and all(
                            f[k] == other["arms"]["true_cue"][k]
                            for k in ("png", "length", "stop")
                        ),
                        "Wrong exchanged reply",
                    )
                require(
                    ref["examples"][j]["arms"][arm]["png"] == f["png"]
                    and len(pixels[f["png"]]) == f["length"],
                    "Changed answer",
                )
                options = [
                    {ch.lower() for ch in readings[k] if ch.isascii() and ch.isalpha()}
                    for k in word
                ]
                spelling = (
                    "".join(next(iter(o)) for o in options)
                    if all(len(o) == 1 for o in options)
                    else None
                )
                row[arm] = dict(
                    word=word,
                    cue_index=trace["cue_index"],
                    png=f["png"],
                    cue_source_id=donor["id"],
                    stop=f["stop"],
                    train_df=df[word],
                    common=100 * df[word] >= len(unique),
                    stoplisted=None if spelling is None else spelling in stops,
                    **matches(
                        word,
                        pixels[f["png"]],
                        f["stop"],
                        refs[j][1],
                        refs[1 - j][1],
                        alpha,
                    ),
                )
            ledger.append(row)
    raw = gzip.compress(
        b"".join(
            (json.dumps(r, separators=(",", ":")) + "\n").encode() for r in ledger
        ),
        mtime=0,
    )
    save(OUT / "rows.jsonl.gz", raw)
    result = dict(
        **summarize(ledger),
        distinct_training_glosses=len(unique),
        freeze_sha256=freeze_sha,
        old_freeze_sha256=OLD_SHA,
        exact_ledger_sha256=joined_sha,
        rows_sha256=hashfile(OUT / "rows.jsonl.gz"),
        protocol_sha256=hashfile(ROOT / "references/visual_cue_word_trace_protocol.md"),
        analysis_sha256=hashfile(Path(__file__)),
    )
    save(OUT / "result.json", (json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--joined-ledger-sha256", required=True)
    args = p.parse_args()
    run(args.freeze_sha256, args.joined_ledger_sha256)
