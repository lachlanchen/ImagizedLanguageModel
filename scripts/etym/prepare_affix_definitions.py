"""Prepare WordNet definitions for directly attested, family-separated derivatives."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from zipfile import ZipFile

from ilm import derivative_ink as ink

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/affix_definition_data"
PRIVATE = ROOT / "artifacts/affix_definition_data"
WIKI = ROOT / "datasets/ilm_etym/en/words.jsonl.gz"
WN = ROOT / "data/raw/visual_action_semantics/wordnet.zip"
LKT = Path.home() / "Nutstore Files/Share/LLMRAG/ILM/knowledge-graph.sqlite3"
PROTOCOL = ROOT / "references/affix_definition_data_protocol.md"
PINS = {
    WIKI: "cf77f51a5bd9f6d8bc87402c99c4bcc1afc9540f83eb4b01ece78807892ec0d6",
    WN: "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
    LKT: "e2cd516905f2aaccba4b7890fefce98c43752c9afbf357c79bcbdd9d6adaac20",
}
SPLITS = ("fit", "dev", "test")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as fh:
        state = hashlib.sha256()
        for block in iter(lambda: fh.read(1 << 20), b""):
            state.update(block)
        return state.hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def write(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, f"Existing bytes differ at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def jsonl(path, rows):
    write(path, gzip.compress(b"".join(compact(r) + b"\n" for r in rows), mtime=0))


def relation(head, base, form, kind):
    if not all(re.fullmatch("[a-z]+", x) for x in (head, base)) or head == base:
        return None
    pattern = r"([a-z]+)-?" if kind == "prefix" else r"-?([a-z]+)"
    match = re.fullmatch(pattern, form)
    if not match:
        return None
    affix = match[1] + "-" if kind == "prefix" else "-" + match[1]
    return head, base, affix


def attestations():
    triples = defaultdict(list)
    stats = defaultdict(Counter)
    with gzip.open(WIKI, "rt") as stream:
        for i, line in enumerate(stream, 1):
            r = json.loads(line)
            m = r.get("morphemes", [])
            roles = [x["kind"] for x in m]
            if roles == ["prefix", "base"]:
                affix, base = m
            elif roles == ["base", "suffix"]:
                base, affix = m
            else:
                stats["wiktionary"]["without_two_ordered_roles"] += 1
                continue
            key = relation(r["word"], base["form"], affix["form"], affix["kind"])
            if key is None:
                stats["wiktionary"]["invalid_surface"] += 1
                continue
            triples[key].append(
                dict(
                    source="wiktionary",
                    row=i,
                    etymology_number=r.get("etymology_number"),
                )
            )
            stats["wiktionary"]["qualified"] += 1
    by_term = defaultdict(list)
    with sqlite3.connect(LKT.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for sid, word, lang, mid, form, kind, mlang in db.execute("""
            SELECT e.source_entity_id,t.text,t.language,e.target_entity_id,m.form,m.kind,m.language
            FROM training_edges e LEFT JOIN terms t ON t.entity_id=e.source_entity_id
            LEFT JOIN morphemes m ON m.entity_id=e.target_entity_id
            WHERE e.relation='has-component' ORDER BY e.source_entity_id,e.target_entity_id
        """):
            by_term[sid, word, lang].append((mid, form, kind, mlang))
    for (sid, word, lang), parts in by_term.items():
        base = [x for x in parts if x[2] in ("base", "free")]
        affix = [x for x in parts if x[2] in ("prefix", "suffix")]
        if len(parts) != 2 or len(base) != 1 or len(affix) != 1:
            stats["lkt"]["without_unique_typed_pair"] += 1
            continue
        if lang != "en" or any(x[3] != "en" for x in parts):
            stats["lkt"]["non_english"] += 1
            continue
        b, a = base[0], affix[0]
        key = relation(word, b[1], a[1], a[2])
        if key is None:
            stats["lkt"]["invalid_surface"] += 1
            continue
        stats["lkt"]["qualified"] += 1
        triples[key].append(
            dict(source="lkt", term=sid, base=b[0], base_kind=b[2], affix=a[0])
        )
    return triples, stats


def families(triples):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for h, b, _ in triples:
        a, z = sorted((root(h), root(b)))
        parent[z] = a
    return {w: sha(compact(["affix-definition-family-v1", root(w)])) for w in parent}


def definition(gloss):
    return " ".join(re.split(r';\s*"', gloss, maxsplit=1)[0].split())


def dictionary(lemmas):
    meanings = defaultdict(list)
    with ZipFile(WN) as archive:
        write(PUBLIC / "WORDNET-LICENSE.txt", archive.read("wordnet/LICENSE"))
        for pos in ("noun", "verb", "adj", "adv"):
            data = archive.read("wordnet/data." + pos)
            for line in archive.read("wordnet/index." + pos).splitlines():
                if line.startswith(b" "):
                    continue
                fields = line.decode("ascii").split()
                word = fields[0]
                if word not in lemmas:
                    continue
                n = int(fields[2])
                for rank, offset in enumerate(fields[-n:], 1):
                    start = int(offset)
                    record = data[start : data.index(b"\n", start)]
                    require(
                        record.startswith((offset + " ").encode()),
                        "Bad synset byte offset",
                    )
                    gloss = record.split(b" | ", 1)[1].decode("utf-8")
                    meanings[word].append(
                        (definition(gloss), dict(pos=pos, rank=rank, offset=offset))
                    )
    return meanings


def normalized(s):
    return tuple(re.findall(r"[a-z0-9]+", s.lower()))


def cue_leaks(head, base, affix, cue, targets):
    tokens = normalized(cue)
    if head in tokens:
        return True
    fields = {normalized(x) for x in (head, base, affix, cue)}
    for target in targets:
        t = normalized(target)
        if (
            not t
            or t in fields
            or any(tokens[i : i + len(t)] == t for i in range(len(tokens) - len(t) + 1))
        ):
            return True
    return False


def usable(s):
    return bool(s) and all(32 <= ord(c) <= 126 for c in s)


def membership(attest):
    return "+".join(sorted({r["source"] for r in attest}))


def build():
    for path, pin in PINS.items():
        require(file_sha(path) == pin, "Changed input " + path.name)
    triples, source_stats = attestations()
    groups = families(triples)
    meanings = dictionary(groups)
    stats = defaultdict(Counter)
    rows = []
    surfaces = defaultdict(set)
    for (head, base, affix), attest in triples.items():
        counts = stats[membership(attest)]
        counts["triples"] += 1
        if not meanings.get(head) or not meanings.get(base):
            counts[
                "missing_"
                + "_and_".join(
                    s
                    for s, w in (("head", head), ("base", base))
                    if not meanings.get(w)
                )
            ] += 1
            continue
        cue, base_address = meanings[base][0]
        addresses = defaultdict(list)
        for target, address in meanings[head]:
            addresses[target].append(address)
        targets = list(addresses)
        if not all(usable(s) for s in (cue, *targets)):
            counts["unrenderable"] += 1
            continue
        if cue_leaks(head, base, affix, cue, targets):
            counts["cue_leak"] += 1
            continue
        group = groups[head]
        bucket = int(group, 16) % 10
        split = "fit" if bucket < 8 else "dev" if bucket == 8 else "test"
        row = dict(
            id=sha(compact(["affix-definition-row-v1", head, base, affix])),
            group=group,
            head=head,
            base=base,
            affix=affix,
            base_gloss=cue,
            attestations=attest,
            base_address=base_address,
        )
        ref = dict(
            id=row["id"], definitions=targets, addresses=list(addresses.values())
        )
        for s in (cue, *targets):
            surfaces[normalized(s)].add(split)
        rows.append((split, row, ref))
    admitted = defaultdict(list)
    for split, row, ref in sorted(rows, key=lambda x: x[1]["id"]):
        counts = stats[membership(row["attestations"])]
        if any(len(surfaces[normalized(s)]) > 1 for s in ref["definitions"]):
            counts["cross_fold_gloss"] += 1
            continue
        counts["admitted_" + split] += 1
        fields = {k: row[k] for k in ink.FIELDS}
        png = ink.source(**fields)
        require(ink.read_source(png) == fields, "Optical source readback failed")
        row["source"] = sha(png)
        admitted[split].append((row, ref))
    summarize(admitted, source_stats, stats)


def summarize(admitted, source_stats, stats):
    counts = {}
    files = {}
    private = {}
    seen_words = set()
    seen_targets = set()
    seen_cues = set()
    seen_png = set()
    for split in SPLITS:
        rows = admitted[split]
        words = {r[k] for r, _ in rows for k in ("head", "base")}
        targets = {normalized(s) for _, ref in rows for s in ref["definitions"]}
        cues = {normalized(r["base_gloss"]) for r, _ in rows}
        images = {r["source"] for r, _ in rows}
        require(
            not (
                words & seen_words
                or targets & (seen_targets | seen_cues)
                or cues & seen_targets
                or images & seen_png
            ),
            "Cross-fold leakage",
        )
        require(len(images) == len(rows), "Duplicate source PNG")
        seen_words.update(words)
        seen_targets.update(targets)
        seen_cues.update(cues)
        seen_png.update(images)
        counts[split] = dict(
            rows=len(rows),
            groups=len({r["group"] for r, _ in rows}),
            heads=len({r["head"] for r, _ in rows}),
            alternatives=sum(len(t["definitions"]) for _, t in rows),
            multiple_senses=sum(len(t["definitions"]) > 1 for _, t in rows),
            distinct_normalized_definitions=len(targets),
            affixes=len({r["affix"] for r, _ in rows}),
            morphology=dict(Counter(membership(r["attestations"]) for r, _ in rows)),
        )
        name = "fit.jsonl.gz" if split == "fit" else split + ".sources.jsonl.gz"
        jsonl(PUBLIC / name, (r | t if split == "fit" else r for r, t in rows))
        files[name] = file_sha(PUBLIC / name)
        if split != "fit":
            name = split + ".references.jsonl.gz"
            jsonl(PRIVATE / name, (t for _, t in rows))
            private[name] = file_sha(PRIVATE / name)
    files["WORDNET-LICENSE.txt"] = file_sha(PUBLIC / "WORDNET-LICENSE.txt")
    receipt = dict(
        counts=counts,
        morphology_rows=source_stats,
        eligibility_by_attestation=stats,
        files=files,
        private=private,
        bindings={
            str(p.relative_to(ROOT)): file_sha(p)
            for p in (PROTOCOL, Path(__file__).resolve(), Path(ink.__file__), WIKI, WN)
        },
        lkt=dict(
            archive=LKT.name,
            sha256=PINS[LKT],
            receipt_sha256=file_sha(LKT.with_name("README.md")),
            view="training_edges",
            licence="Private working graph. No grant of book redistribution.",
        ),
        font_sha256=file_sha(Path(ink.FONTS["primary"])),
        credit="English Wiktionary contributors via Kaikki/Wiktextract, CC BY-SA 4.0 (morphology); WordNet 3.0, Princeton University, original licence included; LKT accepted book-backed factual links only.",
        checks=dict(
            all_sources_png_roundtripped=True,
            cross_fold_whole_target_or_cue_collisions=0,
            cross_fold_head_or_base_overlap=0,
            cross_fold_source_png_overlap=0,
        ),
    )
    write(
        PUBLIC / "preparation.json",
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(json.dumps(counts), file_sha(PUBLIC / "preparation.json"), flush=True)


if __name__ == "__main__":
    build()
