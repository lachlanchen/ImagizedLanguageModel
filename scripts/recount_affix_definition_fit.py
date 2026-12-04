"""Read the actual FIT synsets and morphology addresses independently of the preparation."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sqlite3
from zipfile import ZipFile

from scripts.etym import affix_definition_data as data

WIKI = data.ROOT / "datasets/ilm_etym/en/words.jsonl.gz"
WORDNET = data.ROOT / "data/raw/visual_action_semantics/wordnet.zip"
LKT = Path.home() / "Nutstore Files/Share/LLMRAG/ILM/knowledge-graph.sqlite3"


def verify():
    fit = list(data.train())
    prep = data.manifest()
    for path in (WIKI, WORDNET):
        data.check(
            data.sha(path) == prep["bindings"][str(path.relative_to(data.ROOT))],
            "Unbound source",
        )
    loc = defaultdict(list)
    for r in fit:
        for a in r["attestations"]:
            data.check(a["source"] == "wiktionary", "Unexpected morphology source")
            loc[a["row"]].append((r, a["etymology_number"]))
    seen = set()
    with gzip.open(WIKI, "rt") as f:
        for i, line in enumerate(f, 1):
            if i not in loc:
                continue
            original = json.loads(line)
            for r, num in loc[i]:
                side = "prefix" if r["affix"].endswith("-") else "suffix"
                pair = [("base", r["base"]), (side, r["affix"].strip("-"))]
                if side == "prefix":
                    pair.reverse()
                data.check(
                    original["word"] == r["head"]
                    and original.get("etymology_number") == num
                    and [
                        (x["kind"], x["form"].strip("-")) for x in original["morphemes"]
                    ]
                    == pair,
                    "Detached Wiktionary parts",
                )
            seen.add(i)
    data.check(seen == loc.keys(), "Missing Wiktionary row")
    vocab = {r[k] for r in fit for k in ("head", "base")}
    senses = defaultdict(list)
    with ZipFile(WORDNET) as wn:
        for pos in ("noun", "verb", "adj", "adv"):
            index = wn.read("wordnet/index." + pos).decode("ascii").splitlines()
            raw = wn.read("wordnet/data." + pos)
            for line in index:
                if line.startswith(" "):
                    continue
                lemma, _, ns, pc, *tail = line.split()
                if lemma not in vocab:
                    continue
                offsets = tail[int(pc) + 2 :]
                data.check(len(offsets) == int(ns), "Wrong index extent")
                for rank, offset in enumerate(offsets, 1):
                    start = int(offset)
                    record = raw[start : raw.index(b"\n", start)]
                    data.check(
                        record.split(maxsplit=1)[0].decode() == offset,
                        "Wrong original address",
                    )
                    gloss = record.partition(b" | ")[2].decode()
                    text = " ".join(re.split(r';\s*"', gloss, 1)[0].split())
                    senses[lemma].append(
                        (text, dict(pos=pos, rank=rank, offset=offset))
                    )
    for r in fit:
        data.check(
            (r["base_gloss"], r["base_address"]) == senses[r["base"]][0],
            "Wrong first base gloss",
        )
        meanings = defaultdict(list)
        for text, addr in senses[r["head"]]:
            meanings[text].append(addr)
        data.check(
            list(meanings) == r["definitions"]
            and list(meanings.values()) == r["addresses"],
            "Wrong head alternatives",
        )
    data.check(data.sha(LKT) == prep["lkt"]["sha256"], "Wrong LKT snapshot")
    with sqlite3.connect(LKT.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        edge_roles = dict(
            db.execute("""SELECT m.kind, count(*) FROM training_edges e
          LEFT JOIN morphemes m ON m.entity_id=e.target_entity_id WHERE relation='has-component'
          GROUP BY m.kind""")
        )
        source_count = db.execute(
            "SELECT count(distinct source_entity_id) FROM training_edges WHERE relation='has-component'"
        ).fetchone()[0]
    data.check(not ({"base", "free"} & edge_roles.keys()), "Unaccounted LKT base role")
    counts = Counter()
    for r in fit:
        counts["target_synset_addresses"] += sum(map(len, r["addresses"]))
        counts["target_surfaces"] += len(r["definitions"])
        counts["surfaces_containing_double_quote"] += sum(
            '"' in s for s in r["definitions"]
        )
    result = dict(
        preparation_sha256=data.PREPARATION_SHA256,
        verified_fit_rows=len(fit),
        wiktionary_source_rows=len(seen),
        lkt_distinct_component_sources=source_count,
        lkt_edges_by_role=edge_roles,
        binding_script_sha256=data.sha(Path(__file__).resolve()),
        **counts,
    )
    path = data.PUBLIC / "fit_recount.json"
    raw = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        data.check(raw == path.read_bytes(), "Changed FIT recount")
    else:
        path.write_bytes(raw)
    print(json.dumps(result), data.sha(path))


if __name__ == "__main__":
    verify()
