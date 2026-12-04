"""Re-enumerate the word translation registry in SQLite and replay original public/private images."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from scripts.etym import prepare_word_translation_sources as prep

base, data, H, require = prep.base, prep.data, prep.H, prep.require
PREP_SHA = "44aa3d7591157d538cf7c84640c2dcfd23bae55901f3575a7e38633b1cdee470"


def main():
    require(H(data.RECEIPT) == PREP_SHA, "Wrong external release")
    info = data.receipt()
    for name, h in info["files"].items():
        path = (
            data.PRIVATE
            if name in ("english_pngs.zip", "references.jsonl.gz")
            else data.PUBLIC
        ) / name
        require(H(path) == h, "Changed payload " + name)
    links, meta, bases, zf, ef, cmap, bank, comp, historical, flags, stats = (
        base.inputs_for_selection()
    )
    old_sources = list(prep.old.inputs())
    excluded = historical | {int(s.component.rsplit("-", 1)[1]) for s in old_sources}
    dev = list(data.kaikki_readings())
    dz, de, _, _ = base.surfaces(
        {r["head"] for r in dev} | {v["text"] for r in dev for v in r["examples"]},
        {v["text"] for r in dev for v in r["candidates"]},
    )
    zh_veto = {(k, v) for fac in dz.values() for k, v in fac.items()}
    en_veto = {(k, v) for fac in de.values() for k, v in fac.items()}
    edges = defaultdict(list)
    for z, e in links:
        edges[z].append(e)
        if (z in meta and zh_veto.intersection(zf[meta[z].text].items())) or (
            e in meta and en_veto.intersection(ef[meta[e].text].items())
        ):
            excluded.add(comp[z])
    require(
        len(excluded) == info["stats"]["total_vetoed_components"], "Family veto differs"
    )
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE possible (component INTEGER,z INTEGER,length INTEGER)")
    db.create_function(
        "rank",
        2,
        lambda prefix, i: sha256(
            f"word-translation-{prefix}-v1|{i}".encode()
        ).hexdigest(),
    )
    valid = {}
    for z, others in edges.items():
        if (
            z not in meta
            or comp[z] in excluded
            or base.why_zh(meta[z], zf[meta[z].text]) != "eligible"
            or bases.get(z) != 0
        ):
            continue
        alts = sorted(
            e
            for e in others
            if e in meta and base.why_en(meta[e], ef[meta[e].text]) == "eligible"
        )
        if any(bases.get(e) == z for e in alts) and any(
            base.END.search(meta[e].text) and len(base.WORDS.findall(meta[e].text)) >= 2
            for e in alts
        ):
            valid[z] = alts
            db.execute(
                "INSERT INTO possible VALUES (?,?,?)", (comp[z], z, len(meta[z].text))
            )
    rows = db.execute("""
    WITH by_family AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY component ORDER BY rank('source',z),z) AS ri FROM possible),
    strata AS (SELECT component,z,NTILE(4) OVER (ORDER BY length,component) AS quartile FROM by_family WHERE ri=1),
    within_strata AS (SELECT *,ROW_NUMBER() OVER (PARTITION BY quartile ORDER BY rank('component',component),component) AS pos FROM strata)
    SELECT component,z,quartile FROM within_strata WHERE pos<=32 ORDER BY quartile,pos
    """).fetchall()
    db.close()
    src = list(data.inputs())
    refs = list(prep.native.read_rows(data.PRIVATE / "references.jsonl.gz"))
    credits = [
        json.loads(b)
        for b in (data.PUBLIC / "source_credits.jsonl").read_bytes().splitlines()
    ]
    count = Counter()
    with ZipFile(data.PRIVATE / "english_pngs.zip") as english:
        for (c, z, q), s, r, cred in zip(rows, src, refs, credits, strict=True):
            require(
                cred["length_quartile"] == q
                and cred["source_id"] == z
                and s.id == r["id"] == "wt-" + base.h(f"word-translation-query-v1|{z}")
                and s.component == f"tatoeba-cmn-{c}"
                and cred["contributor"] == meta[z].author
                and s.source_text == meta[z].text,
                "Chinese ranking, address or credit differs",
            )
            require(
                s.png
                == prep.old.upstream.png(tuple(cmap[ch] for ch in meta[z].text), bank),
                "Chinese bytes differ",
            )
            for a, e in zip(r["alternatives"], valid[z], strict=True):
                raw = prep.old.upstream.png(
                    tuple(cmap[ch] for ch in meta[e].text), bank
                )
                require(
                    a["sentence_id"] == e
                    and a["text"] == meta[e].text
                    and a["credit"]
                    == f"Tatoeba sentence #{e} ({meta[e].author}), CC BY 2.0 FR"
                    and raw == english.read(a["png_sha256"] + ".png")
                    and comp[e] == c,
                    "English attachment, image or credit differs",
                )
                count["english_pngs"] += 1
            count["chinese_pngs"] += 1
    cases = list(data.kaikki_sources())
    for r, v in zip(cases, prep.senses.dev_sources(), strict=True):
        require(r["id"] == v["id"], "Kaikki order differs")
        for h, keys in [
            (r["head"], v["head"]),
            *(
                (a["png"], b["keys"])
                for k in ("examples", "candidates")
                for a, b in zip(r[k], v[k], strict=True)
                if a["id"] == b["id"]
            ),
        ]:
            # The preparation verified the portable native decoding; verify this public accessor too.
            raw = data.kaikki_png(h)
            require(
                prep.physical(raw) == prep.corpus.digest(bytes.fromhex("".join(keys))),
                "Historical native pixels differ",
            )
            count["dictionary_png_instances"] += 1
    require(
        count["dictionary_png_instances"] == 1020, "Historical option/usage ID differs"
    )
    payload = dict(
        preparation_sha256=PREP_SHA,
        implementation_sha256=H(Path(__file__)),
        sqlite_ranked_rows=len(rows),
        all_linked_selected_nodes=sum(c in {r[0] for r in rows} for c in comp.values()),
        excluded_components=len(excluded),
        selected_component_collisions=sum(c in excluded for c, z, q in rows),
        **count,
    )
    path = data.PUBLIC / "recount.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == payload, "Existing recount differs")
    else:
        prep.corpus.dump(path, payload)
    print(H(path), flush=True)


if __name__ == "__main__":
    main()
