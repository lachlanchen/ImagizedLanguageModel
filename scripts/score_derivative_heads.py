"""Independent head-only scores and first-indexed public base-sense page replay."""

from collections import Counter, defaultdict
import gzip
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    compact,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)

ROOT = Path("references/evidence")
EMIT, EXP, REPLAY, OUT = [
    ROOT / n
    for n in (
        "derivative_head_only",
        "derivative_head_exposure",
        "derivative_head_replay",
        "derivative_head_assessment",
    )
]
NATIVE = "d6df734f5c5ee6ffde0a7aa184bd4ced03b268dbcf24e249b1bb51fdb9d6c596"
EXPOSURE = "7d508d2fb465209999e9a7197f6c84baf749d6ef2493da738a865a802f5ada5d"
EXPOSURE_ROWS = "a0da75771bc3142775722b8438123634dae50b235aec596b808278994e502aba"
STRIPS = "d85af331137dac523bbf6b54f63ca0c34e42853cd2188efee74703f599b7d3b5"
WORDNET = Path("data/raw/visual_action_semantics/wordnet.zip")
ARMS = ("program", "nearest", "joint", "literal")
COMPARISONS = (("program", "nearest"), ("joint", "literal"), ("joint", "program"))


def verified(path, pin):
    require(file_sha(path) == pin, "Changed receipt: " + str(path))
    manifest = read(path)
    for name, digest in manifest.get("bindings", {}).items():
        require(file_sha(Path(name)) == digest, "Changed binding: " + name)
    for name, digest in manifest.get("files", {}).items():
        require(file_sha(path.parent / name) == digest, "Changed file: " + name)
    return manifest


def first_senses(bases):
    """Read only the first indexed record of an already disclosed input base."""
    offsets = {}
    result = {}
    with ZipFile(WORDNET) as z:
        for pos in ("noun", "verb", "adj", "adv"):
            with z.open("wordnet/index." + pos) as index:
                for line in index:
                    if line.startswith(b" "):
                        continue
                    fields = line.split()
                    name = fields[0].decode("ascii")
                    if name in bases and name not in offsets:
                        count = int(fields[2])
                        offsets[name] = (pos, fields[-count].decode("ascii"))
            names = sorted(
                (int(addr), name, addr)
                for name, (p, addr) in offsets.items()
                if p == pos
            )
            with z.open("wordnet/data." + pos) as records:
                for offset, name, address in names:
                    records.seek(offset)
                    raw = records.readline()
                    require(
                        raw[:8].decode() == address, "Wrong indexed WordNet location"
                    )
                    gloss = raw.decode("utf-8").partition(" | ")[2]
                    wording = " ".join(re.split(r';\s*"', gloss, maxsplit=1)[0].split())
                    result[name] = dict(
                        text=wording, address=dict(pos=pos, rank=1, offset=address)
                    )
    require(set(result) == bases, "Missing first indexed base sense")
    return result


def summary(rows):
    detail = {}
    for a in ARMS:
        outputs = [r["arms"][a] for r in rows]
        detail[a] = dict(
            base=sum(v["base_hit"] for v in outputs),
            affix=sum(v["affix_hit"] for v in outputs),
            joint=sum(v["exact"] for v in outputs),
            abstain=sum(v["status"] != "ok" for v in outputs),
            base_only=sum(v["base_hit"] and not v["affix_hit"] for v in outputs),
            affix_only=sum(v["affix_hit"] and not v["base_hit"] for v in outputs),
            neither=sum(not v["base_hit"] and not v["affix_hit"] for v in outputs),
            reasons=Counter(v["reason"] for v in outputs if v["status"] != "ok"),
            selected_nonliteral=sum(v["nonliteral"] for v in outputs),
            exact_nonliteral=sum(v["exact"] and v["nonliteral"] for v in outputs),
            exact_pages=sum(v["reconstructed_page"] is not None for v in outputs),
        )
    groups = {r["group"] for r in rows}
    return dict(
        rows=len(rows),
        groups=len(groups),
        heads=len({r["head_png"] for r in rows}),
        distinct_bases=len({r["base"] for r in rows}),
        arms=detail,
    )


def compare(rows, a, b, seed):
    by_group = defaultdict(list)
    counts = Counter()
    first = {}
    for r in rows:
        x, y = (r["arms"][m]["exact"] for m in (a, b))
        label = ("both" if y else "gain") if x else ("loss" if y else "neither")
        counts[label] += 1
        if label in ("gain", "loss") and label not in first:
            first[label] = r["id"]
        by_group[r["group"]].append(int(x) - int(y))
    delta = np.array([np.mean(by_group[g]) for g in sorted(by_group)])
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
    return dict(
        rows=len(rows),
        components=len(delta),
        counts={k: counts[k] for k in ("both", "gain", "loss", "neither")},
        row_delta=(counts["gain"] - counts["loss"]) / len(rows),
        component_delta=float(delta.mean()),
        interval=np.percentile(boot, [2.5, 97.5]).tolist(),
        first={k: first.get(k) for k in ("gain", "loss")},
    )


def audit():
    manifest = verified(EMIT / "freeze.json", NATIVE)
    exposure = verified(EXP / "result.json", EXPOSURE)
    strips = verified(REPLAY / "result.json", STRIPS)
    require(
        file_sha(EXP / "rows.jsonl.gz") == exposure["rows_sha256"] == EXPOSURE_ROWS
        and strips["release_sha256"] == NATIVE
        and tuple(manifest["arms"]) == ARMS,
        "Detached cohort",
    )
    prior = read_rows(EXP / "rows.jsonl.gz")
    exps = {r["id"]: r for r in prior}
    strip_rows = read_rows(REPLAY / "rows.jsonl.gz")
    strip_map = {r["id"]: r for r in strip_rows}
    sources = {s: list(data.inputs(s)) for s in SPLITS}
    n = sum(len(v) for v in sources.values())
    require(
        len(exps) == len(prior) == len(strip_map) == len(strip_rows) == n,
        "Repeated or missing case",
    )
    fit_bases = {r["base"] for r in data.train()}
    senses = first_senses({r["base"] for split in sources.values() for r in split})
    result = dict(
        native=NATIVE,
        exposure=EXPOSURE,
        exposure_rows=EXPOSURE_ROWS,
        strips=STRIPS,
        wordnet=file_sha(WORDNET),
        n_fit_bases=len(fit_bases),
        splits={},
    )
    ledger = []
    with ZipFile(EMIT / "heads.zip") as images:
        heads = set()
        deterministic = {}
        for split in SPLITS:
            emitted = read_rows(EMIT / (split + ".emissions.jsonl.gz"))
            analysis = defaultdict(set)
            for r in sources[split]:
                analysis[r["head"]].add((r["base"], r["affix"]))
            members = []
            clean_by_group = {}
            for ordinal, (src, pred) in enumerate(
                zip(sources[split], emitted, strict=True)
            ):
                sid = src["id"]
                admiss = exps[sid]
                require(
                    admiss["ordinal"] == ordinal
                    and pred["split"] == admiss["split"] == split
                    and pred["id"] == sid
                    and pred["group"] == admiss["group"] == src["group"]
                    and pred["source"] == src["source"]
                    and set(pred["arms"]) == set(ARMS),
                    "Wrong occurrence",
                )
                is_clean = admiss["clean"]
                require(
                    is_clean == clean_by_group.setdefault(src["group"], is_clean)
                    and is_clean == (not admiss["group_prior_roles"]),
                    "Exposure rule differs within component",
                )
                head = src["head"]
                page = source_bytes(src)
                chip = images.read(pred["head_png"] + ".png")
                require(
                    sha(page) == src["source"]
                    and sha(chip) == pred["head_png"]
                    and ink.answer(head) == chip
                    and all(v["head"] == head for v in pred["arms"].values()),
                    "Input address changed",
                )
                with Image.open(BytesIO(page)) as original, Image.open(
                    BytesIO(chip)
                ) as isolated:
                    require(
                        isolated.size == (len(head) * ink.WIDTH, ink.HEIGHT)
                        and isolated.tobytes()
                        == original.crop((0, 0, *isolated.size)).tobytes(),
                        "Crop differs",
                    )
                require(
                    deterministic.setdefault(pred["head_png"], pred["arms"])
                    == pred["arms"],
                    "Duplicate head changed",
                )
                heads.add(pred["head_png"] + ".png")
                arm_strips = strip_map[sid]
                require(
                    arm_strips["split"] == split
                    and arm_strips["head_png"] == pred["head_png"],
                    "Wrong strip address",
                )
                sense = senses[src["base"]]
                require(
                    sense["address"] == src["base_address"]
                    and sense["text"] == src["base_gloss"],
                    "Wrong first base sense",
                )
                grades = {}
                for a, v in pred["arms"].items():
                    base, affix = v["base"], v["affix"]
                    base_hit = base == src["base"]
                    affix_hit = affix == src["affix"]
                    hit = base_hit and affix_hit
                    require(
                        (v["status"] == "ok") == bool(base and affix),
                        "Inconsistent abstention",
                    )
                    nonliteral = False
                    if base and affix:
                        flush = (
                            base + affix[1:]
                            if affix.startswith("-")
                            else affix[:-1] + base
                        )
                        nonliteral = flush != head
                    if a in ("joint", "literal") and v["status"] == "ok":
                        require(
                            nonliteral != v["rule"]["literal"],
                            "Unexpected edit classification",
                        )
                    rebuilt = None
                    if hit:
                        target = ink.source(
                            v["head"], base, affix, senses[base]["text"]
                        )
                        require(target == page, "Reconstructed page differs")
                        rebuilt = sha(target)
                    grades[a] = dict(
                        base=base,
                        affix=affix,
                        base_hit=base_hit,
                        affix_hit=affix_hit,
                        exact=hit,
                        status=v["status"],
                        reason=v.get("reason")
                        or ("no_admitted_rule" if v["status"] != "ok" else None),
                        rule=v.get("rule"),
                        witness=v.get("witness"),
                        nonliteral=nonliteral,
                        reconstructed_page=rebuilt,
                        strips=arm_strips["arms"][a],
                    )
                members.append(
                    dict(
                        id=sid,
                        ordinal=ordinal,
                        group=src["group"],
                        split=split,
                        source=src["source"],
                        head_png=pred["head_png"],
                        head=head,
                        base=src["base"],
                        affix=src["affix"],
                        base_address=sense["address"],
                        ambiguous=len(analysis[head]) > 1,
                        novel_base=src["base"] not in fit_bases,
                        clean=is_clean,
                        arms=grades,
                    )
                )
            clean = [r for r in members if r["clean"]]
            datasets = dict(
                full=members,
                clean=clean,
                overlap=[r for r in members if not r["clean"]],
                novel_base=[r for r in members if r["novel_base"]],
                clean_novel_base=[r for r in clean if r["novel_base"]],
                ambiguous=[r for r in members if r["ambiguous"]],
            )
            comparisons = {
                a + "_minus_" + b: compare(clean, a, b, 20261208 + (split == "test"))
                for a, b in COMPARISONS
            }
            stats = {k: summary(sub) for k, sub in datasets.items()}
            passed = {
                a: stats["clean"]["arms"][a]["joint"] / len(clean) > 0.5
                and all(
                    comparisons[a + "_minus_" + b]["interval"][0] > 0
                    for x, b in COMPARISONS
                    if x == a
                )
                for a in ("program", "joint")
            }
            result["splits"][split] = dict(
                strata=stats,
                paired_clean=comparisons,
                passes=passed,
                ambiguous_heads={
                    h: sorted(t) for h, t in analysis.items() if len(t) > 1
                },
            )
            ledger.extend(members)
        require(
            len(images.namelist()) == len(heads) and set(images.namelist()) == heads,
            "Extra or repeated native PNG",
        )
    path = OUT / "rows.jsonl.gz"
    save(path, gzip.compress(b"".join(compact(r) + b"\n" for r in ledger), mtime=0))
    result["rows_sha256"] = file_sha(path)
    result["decisions"] = {
        a: all(s["passes"][a] for s in result["splits"].values())
        for a in ("program", "joint")
    }
    result["script_sha256"] = file_sha(Path(__file__))
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"), result["decisions"])


if __name__ == "__main__":
    audit()
