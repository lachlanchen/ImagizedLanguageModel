"""Prepare a fresh high-provenance Tatoeba roster and a labelled-option-free DEV projection."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from scripts.etym import prepare_fresh_translation_sources as base
from scripts.etym import prepare_kaikki_chinese_senses as senses
from scripts.etym import word_translation_sources as data
from scripts.etym.recount_fresh_translation_sources import physical

old, corpus, H, require, native = (
    base.data,
    base.corpus,
    base.H,
    base.require,
    base.native,
)
OLD_SHA = "1e572e53d6aa9f6fe81eea322ddf8ac8c2b42fde0c22dd5394f0bed019d526ac"
OLD_FREEZE = data.ROOT / "references/evidence/visual_ordered_translation/freeze.json"
OLD_FREEZE_SHA = "75230bec1c0bbb0db331bdebd6f2089a4755e48118b7cd400d6807443d3e1528"


def dictionary():
    require(H(data.USAGE / "freeze.json") == data.USAGE_SHA, "Wrong legacy DEV freeze")
    pin = json.loads((data.USAGE / "freeze.json").read_bytes())
    digest = pin["files"]["pixels.zip"]
    require(H(data.USAGE / "pixels.zip") == digest, "Wrong historical PNG archive")
    require(
        H(senses.RECEIPT)
        == pin["bindings"][str(senses.RECEIPT.relative_to(data.ROOT))],
        "Wrong DEV sources",
    )
    cases, readings = [], []
    palette = senses.palette()
    with ZipFile(data.USAGE / "pixels.zip") as z:

        def image(keys):
            raw = old.upstream.png(keys, palette)
            h = corpus.digest(raw)
            require(raw == z.read(h + ".png"), "Dev native image differs")
            return h

        for r in senses.dev_sources():
            item = dict(id=r["id"], head=image(r["head"]))
            text = dict(id=r["id"], head=r["head_text"], page=r["page"])
            for field in ("examples", "candidates"):
                item[field] = [dict(id=v["id"], png=image(v["keys"])) for v in r[field]]
                text[field] = [dict(id=v["id"], text=v["text"]) for v in r[field]]
                require(
                    len(set(v["png"] for v in item[field])) == len(item[field]) == 2,
                    "Invalid competing pair",
                )
            cases.append(item)
            readings.append(text)
    require(len(cases) == len({r["id"] for r in cases}) == 204, "Unexpected DEV roster")
    return dict(
        freeze_sha256=data.USAGE_SHA,
        archive_sha256=digest,
        original_dev_source_sha256=H(senses.PUBLIC / "dev.sources.jsonl.gz"),
        attribution=json.loads(senses.RECEIPT.read_bytes())["attribution"],
        cases=cases,
        readings=readings,
    )


def older_ids(comp, rec, zf, ef):
    info = old.receipt()
    require(H(old.RECEIPT) == OLD_SHA, "Wrong previous fresh release")
    manifest = old.checked(old.PUBLIC / "source_credits.jsonl", info)
    credits = {
        r["id"]: r["source_id"]
        for r in map(json.loads, manifest.read_bytes().splitlines())
    }
    groups = set()
    zids, eids = set(), set()
    for s, r in zip(
        old.inputs(),
        old.references(freeze_path=OLD_FREEZE, freeze_sha256=OLD_FREEZE_SHA),
        strict=True,
    ):
        z = credits[s.id]
        require(
            s.id == r.id
            and s.component == f"tatoeba-cmn-{comp[z]}"
            and rec[z].text == s.source_text
            and zf[s.source_text]["ink"] == physical(s.png),
            "Old Chinese address differs",
        )
        groups.add(comp[z])
        zids.add(z)
        for ident, t, raw in zip(
            r.original_ids, r.translations, r.target_pngs, strict=True
        ):
            e = int(ident.rsplit("/", 1)[-1])
            require(
                comp[e] == comp[z]
                and rec[e].text == t
                and ef[t]["ink"] == physical(raw),
                "Old English address differs",
            )
            eids.add(e)
    require(
        len(groups) == len(zids) == 128 and len(eids) == 142, "Prior cohort incomplete"
    )
    return groups, zids, eids


def witness_keys(text):
    return {(k, v) for fac in text.values() for k, v in fac.items()}


def select(links, rec, bases, zf, ef, comp, denied):
    adj = defaultdict(list)
    for z, e in links:
        adj[z].append(e)
    reps = {}
    for z, edges in adj.items():
        c = comp[z]
        if (
            c in denied
            or bases.get(z) != 0
            or z not in rec
            or base.why_zh(rec[z], zf[rec[z].text]) != "eligible"
        ):
            continue
        alts = sorted(
            e
            for e in edges
            if e in rec and base.why_en(rec[e], ef[rec[e].text]) == "eligible"
        )
        if not any(bases.get(e) == z for e in alts) or not any(
            len(base.WORDS.findall(rec[e].text)) >= 2 and base.END.search(rec[e].text)
            for e in alts
        ):
            continue
        rank = (base.h("word-translation-source-v1|" + str(z)), z)
        if c not in reps or rank < reps[c][0]:
            reps[c] = (rank, z, alts)
    ordered = sorted(reps, key=lambda c: (len(rec[reps[c][1]].text), c))
    result = []
    for q, part in enumerate(base.split_quartiles(ordered), start=1):
        for c in sorted(
            part, key=lambda c: (base.h("word-translation-component-v1|" + str(c)), c)
        )[:32]:
            _, z, alts = reps[c]
            result.append((c, z, alts, q))
    return result, len(reps), adj


def build():
    require(H(data.PROTOCOL) == data.PROTO_SHA, "Wrong registration")
    for n, digest in base.PINS.items():
        require(H(base.RAW / n) == digest, "Wrong Tatoeba edition")
    projection = dictionary()
    links, rec, bases, zf, ef, cmap, bank, comp, prior, flags, stats = (
        base.inputs_for_selection()
    )
    previous, oldz, olde = older_ids(comp, rec, zf, ef)
    require(not (previous & prior), "Earlier exclusions disagree")
    dz = {r["head"] for r in projection["readings"]} | {
        x["text"] for r in projection["readings"] for x in r["examples"]
    }
    de = {x["text"] for r in projection["readings"] for x in r["candidates"]}
    dzh, den, _, _ = base.surfaces(dz, de)
    zkeys, ekeys = witness_keys(dzh), witness_keys(den)
    affected_z = {
        z
        for z in set(z for z, e in links)
        if z in rec and zf[rec[z].text].items() & zkeys
    }
    affected_e = {
        e
        for e in set(e for z, e in links)
        if e in rec and ef[rec[e].text].items() & ekeys
    }
    dictionary_groups = {comp[i] for i in affected_z | affected_e}
    denied = prior | previous | dictionary_groups
    selected, eligible, adj = select(links, rec, bases, zf, ef, comp, denied)
    stats.update(
        old_external_families=len(previous),
        old_external_source_ids=len(oldz),
        old_external_reference_ids=len(olde),
        old_external_linked_nodes=sum(c in previous for c in comp.values()),
        kaikki_dev_matching_chinese_nodes=len(affected_z),
        kaikki_dev_matching_english_nodes=len(affected_e),
        kaikki_dev_matching_components=len(dictionary_groups),
        kaikki_dev_additional_components=len(dictionary_groups - (prior | previous)),
        total_vetoed_components=len(denied),
        total_vetoed_links=sum(comp[z] in denied for z, e in links),
        eligible_tier1_families=eligible,
    )
    data.PRIVATE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=data.PRIVATE) as name:
        stage = Path(name)
        corpus.dump(stage / "kaikki_dev.json", projection)
        rows, credits, refs = [], [], []
        skipped = Counter()
        target_lengths = []
        english_authors = set()
        proof = Counter()
        with ZipFile(stage / "sources.zip", "w") as public, ZipFile(
            stage / "english_pngs.zip", "w"
        ) as private:
            for c, z, alts, q in selected:
                s = rec[z]
                ident = "wt-" + base.h("word-translation-query-v1|" + str(z))
                png = old.upstream.png(tuple(cmap[ch] for ch in s.text), bank)
                zh_ink = physical(png)
                require(
                    zh_ink == zf[s.text]["ink"]
                    and c not in denied
                    and not any(flags[z].values())
                    and not (zf[s.text].items() & zkeys),
                    "Chinese overlap or ink drift",
                )
                public.writestr(ZipInfo(ident + ".png"), png)
                rows.append(
                    dict(
                        id=ident,
                        domain="tatoeba",
                        component=f"tatoeba-cmn-{c}",
                        zh_ink=zh_ink,
                        png_sha256=corpus.digest(png),
                        member=ident + ".png",
                        source_text=s.text,
                    )
                )
                credits.append(
                    dict(
                        id=ident,
                        source_id=z,
                        contributor=s.author,
                        source_url=f"https://tatoeba.org/en/sentences/show/{z}",
                        date_added=s.created,
                        length_quartile=q,
                    )
                )
                alternatives = []
                for e in alts:
                    en = rec[e]
                    raw = old.upstream.png(tuple(cmap[ch] for ch in en.text), bank)
                    h = corpus.digest(raw)
                    require(
                        physical(raw) == ef[en.text]["ink"]
                        and comp[e] == c
                        and not any(flags[e].values())
                        and not (ef[en.text].items() & ekeys),
                        "English overlap or ink drift",
                    )
                    if h + ".png" not in private.NameToInfo:
                        private.writestr(ZipInfo(h + ".png"), raw)
                    target_lengths.append(len(en.text))
                    english_authors.add(en.author)
                    direction = (
                        "english_based_on_mandarin"
                        if bases.get(e) == z
                        else "direct_link_only_or_other_base"
                    )
                    proof[direction] += 1
                    alternatives.append(
                        dict(
                            sentence_id=e,
                            text=en.text,
                            credit=f"Tatoeba sentence #{e} ({en.author}), CC BY 2.0 FR",
                            date_added=en.created,
                            english_base=bases.get(e),
                            direction=direction,
                            en_ink=ef[en.text]["ink"],
                            png_sha256=h,
                        )
                    )
                for e in set(adj[z]) - set(alts):
                    skipped[
                        base.why_en(rec.get(e), ef[rec[e].text] if e in rec else {})
                    ] += 1
                refs.append(
                    dict(
                        id=ident,
                        source_id=z,
                        source_base=bases[z],
                        tier=1,
                        alternatives=alternatives,
                    )
                )
        for n, records in (("sources.jsonl", rows), ("source_credits.jsonl", credits)):
            with (stage / n).open("wb") as f:
                f.writelines(native.line(r) for r in records)
        corpus.json_rows(stage / "references.jsonl.gz", refs)
        components = {c for c, z, alts, q in selected}
        require(
            len(components) == len(selected) and not components & denied,
            "Component collision",
        )
        stats.update(
            queries=len(rows),
            shortfall=128 - len(rows),
            selected_quartiles=Counter(r["length_quartile"] for r in credits),
            mandarin_cells=[
                min((len(s["source_text"]) for s in rows), default=None),
                max((len(s["source_text"]) for s in rows), default=None),
            ],
            selected_references=len(target_lengths),
            selected_alternatives_counts=Counter(len(r["alternatives"]) for r in refs),
            skipped_alternatives=skipped,
            english_cells=[
                min(target_lengths, default=None),
                max(target_lengths, default=None),
            ],
            english_targets_over_192=sum(n > 192 for n in target_lengths),
            sources_with_all_targets_over_192=sum(
                all(len(a["text"]) > 192 for a in r["alternatives"]) for r in refs
            ),
            mandarin_contributors=len({r["contributor"] for r in credits}),
            english_contributors=len(english_authors),
            direction_counts=proof,
            selected_linked_nodes=sum(c in components for c in comp.values()),
            selected_linked_prior_collisions=sum(c in denied for c in components),
            quartile_ranges={
                str(q): [min(a), max(a)]
                for q in range(1, 5)
                if (a := [len(rec[z].text) for c, z, alts, i in selected if i == q])
            },
        )
        info = dict(
            protocol_sha256=data.PROTO_SHA,
            api_sha256=H(Path(data.__file__)),
            builder_sha256=H(Path(__file__)),
            graph_builder_sha256=H(Path(base.__file__)),
            prior_preparation_sha256=OLD_SHA,
            prior_emission_sha256=OLD_FREEZE_SHA,
            official_files=base.PINS,
            font_sha256=native.FONT_HASH,
            kaikki_freeze_sha256=data.USAGE_SHA,
            stats=stats,
            files={p.name: H(p) for p in stage.iterdir()},
        )
        corpus.dump(stage / "preparation.json", info)
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "preparation.json"):
            dest = (
                data.PRIVATE
                if p.name in ("references.jsonl.gz", "english_pngs.zip")
                else data.PUBLIC
            ) / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                require(H(dest) == H(p), f"Existing release differs: {dest.name}")
            else:
                p.replace(dest)
    print(
        "Sources, alternatives, eligible tier-one components, preparation SHA:",
        len(rows),
        len(target_lengths),
        eligible,
        H(data.RECEIPT),
        flush=True,
    )


if __name__ == "__main__":
    build()
