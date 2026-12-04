"""Verify the new cohort by graph traversal, original sentence addresses and native image replay."""

from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps

from scripts.etym import prepare_fresh_translation_sources as prep

data, corpus, native = prep.data, prep.corpus, prep.native
H, require = prep.H, prep.require
SEAL = "1e572e53d6aa9f6fe81eea322ddf8ac8c2b42fde0c22dd5394f0bed019d526ac"


def ancestry(i, parents):
    """Record every available ancestor, also admitting a finite cycle in the source metadata."""
    chain = set()
    while i and i not in chain:
        chain.add(i)
        i = parents.get(i)
    return {("base", i) for i in chain}


def physical(raw):
    with Image.open(BytesIO(raw)) as im:
        require(
            im.format == "PNG"
            and im.mode == "L"
            and im.height == 32
            and im.width % 32 == 0,
            "Bad strip",
        )
        ink = ImageOps.invert(im)
        keys = tuple(
            corpus.digest(ink.crop((x, 0, x + 32, 32)).tobytes())
            for x in range(0, im.width, 32)
        )
        return corpus.digest(bytes.fromhex("".join(keys)))


def recount():
    require(H(data.RECEIPT) == SEAL, "Source release differs")
    release = data.receipt()
    for n, v in prep.PINS.items():
        require(H(prep.RAW / n) == v, "Wrong original edition")
    links, meta, parents = prep.official()
    old, prior = prep.history()
    sides = [set(s) for s in zip(*links)]
    zids, eids = sides
    zf, ef, cmap, bank = prep.surfaces(
        {meta[i].text for i in zids if i in meta} | {r[1] for r in old},
        {meta[i].text for i in eids if i in meta} | {r[2] for r in old},
    )
    old_tokens = set()
    for _, zh, en, zi, ei in old:
        for lang, features, ident in [("cmn", zf[zh], zi), ("eng", ef[en], ei)]:
            old_tokens.update((lang, k, v) for k, v in features.items())
            if ident:
                old_tokens.update(ancestry(ident, parents))
    for r in native.read_rows(corpus.OUT / "train.jsonl.gz"):
        if r["domain"] == "paws":
            for lang, k, p in [
                ("cmn", "ink", "zh_ink"),
                ("cmn", "simple", "zh_norm"),
                ("eng", "ink", "en_ink"),
                ("eng", "norm", "en_norm"),
            ]:
                old_tokens.add((lang, k, r[p]))
    neighbors = defaultdict(list)
    for z, e in links:
        neighbors[z].append(e)
        neighbors[e].append(z)
    node_tokens = {}
    buckets = defaultdict(list)
    touched = set()
    for lang, ids, features in [("cmn", zids, zf), ("eng", eids, ef)]:
        for i in ids:
            keys = ancestry(i, parents)
            if i in meta:
                keys.update((lang, k, v) for k, v in features[meta[i].text].items())
            if keys & old_tokens:
                touched.add(i)
            node_tokens[i] = keys
            for k in keys:
                buckets[k].append(i)
    seen = set()
    root = {}
    blocked = set()
    groups = {}
    for seed in zids:
        if seed in seen:
            continue
        nodes = set()
        todo = [seed]
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                nodes.add(i)
                todo.extend(neighbors[i])
                for k in node_tokens[i]:
                    todo.extend(buckets.pop(k, ()))
        name = min(nodes & zids)
        groups[name] = nodes
        if nodes & touched:
            blocked.add(name)
        root.update((i, name) for i in nodes)
    s = release["stats"]
    require(
        len(groups) == s["linked_components"]
        and len(blocked) == s["vetoed_components"]
        and sum(root[z] in blocked for z, e in links) == s["vetoed_links"],
        "Graph recount differs",
    )

    # All selected items came from the first priority tier. Reproduce its entire rank cut.
    winners = {}
    for z in zids:
        c = root[z]
        if c in blocked or z not in meta or parents.get(z) != 0:
            continue
        zh = meta[z]
        if prep.why_zh(zh, zf[zh.text]) != "eligible":
            continue
        alts = [
            e
            for e in neighbors[z]
            if e in meta and prep.why_en(meta[e], ef[meta[e].text]) == "eligible"
        ]
        if not (
            any(parents.get(e) == z for e in alts)
            and any(
                len(prep.WORDS.findall(meta[e].text)) >= 2
                and prep.END.search(meta[e].text)
                for e in alts
            )
        ):
            continue
        key = (prep.h("fresh-translation-source-v1|" + str(z)), z)
        winners[c] = min(winners.get(c, key), key)
    require(
        len(winners) == s["eligible_components_per_best_tier"]["1"] >= 128,
        "Tier census differs",
    )
    ordered = sorted(winners, key=lambda c: (len(meta[winners[c][1]].text), c))
    expected = []

    def boundary(j):
        q, k = divmod(len(ordered), 4)
        return q * j + min(k, j)

    for q in range(4):
        quartile = ordered[boundary(q) : boundary(q + 1)]
        ranked = sorted(
            quartile,
            key=lambda c: (prep.h("fresh-translation-component-v1|" + str(c)), c),
        )
        expected.extend((c, winners[c][1]) for c in ranked[:32])
    credits = list(
        map(
            json.loads,
            data.checked(data.PUBLIC / "source_credits.jsonl", release)
            .read_bytes()
            .splitlines(),
        )
    )
    refs = []
    count = 0
    own = 0
    component_nodes = 0
    with ZipFile(data.checked(data.PRIVATE / "english_pngs.zip", release)) as english:
        used = set()
        for query, cred, (component, z) in zip(
            data.inputs(), credits, expected, strict=True
        ):
            src = meta[z]
            qid = "ft-" + prep.h("fresh-translation-query-v1|" + str(z))
            native_zh = data.upstream.png(tuple(cmap[ch] for ch in src.text), bank)
            require(
                qid == query.id == cred["id"]
                and query.source_text == src.text
                and cred["source_id"] == z
                and src.author == cred["contributor"]
                and query.component == "tatoeba-cmn-" + str(component)
                and query.png == native_zh
                and physical(query.png) == zf[src.text]["ink"],
                "Wrong Chinese projection",
            )
            nodes = groups[component]
            require(
                nodes.isdisjoint(touched), "Selected component intersects prior data"
            )
            component_nodes += len(nodes)
            alternatives = []
            for e in sorted(neighbors[z]):
                en = meta.get(e)
                if en is None or prep.why_en(en, ef[en.text]) != "eligible":
                    continue
                raw = data.upstream.png(tuple(cmap[ch] for ch in en.text), bank)
                digest = corpus.digest(raw)
                require(
                    raw == english.read(digest + ".png")
                    and physical(raw) == ef[en.text]["ink"],
                    "Wrong English strip",
                )
                used.add(digest + ".png")
                direction = (
                    "english_based_on_mandarin"
                    if parents.get(e) == z
                    else "mandarin_based_on_english"
                    if parents.get(z) == e
                    else "direct_link_only_or_other_base"
                )
                own += direction == "english_based_on_mandarin"
                alternatives.append(
                    dict(
                        sentence_id=e,
                        text=en.text,
                        en_ink=ef[en.text]["ink"],
                        png_sha256=digest,
                        credit=f"Tatoeba sentence #{e} ({en.author}), CC BY 2.0 FR",
                        date_added=en.created,
                        english_base=parents.get(e),
                        direction=direction,
                    )
                )
            count += len(alternatives)
            refs.append(
                dict(
                    id=qid,
                    source_id=z,
                    source_base=0,
                    tier=1,
                    alternatives=alternatives,
                )
            )
        require(used == set(english.namelist()), "Unexpected English archive member")
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        test = Path(tmp) / "reproduced.jsonl.gz"
        corpus.json_rows(test, refs)
        require(
            H(test)
            == release["files"]["references.jsonl.gz"]
            == H(data.PRIVATE / "references.jsonl.gz"),
            "Reconstructed reference file differs",
        )
    result = dict(
        preparation_sha256=SEAL,
        implementation_sha256=H(Path(__file__)),
        original_link_rows=len(links),
        linked_components=len(groups),
        vetoed_components=len(blocked),
        tier1_component_recount=len(winners),
        source_order_and_pngs_replayed=len(refs),
        reference_links_and_pngs_replayed=count,
        selected_component_linked_nodes=component_nodes,
        selected_component_prior_hits=0,
        explicitly_based_english=own,
        ordered_reference_sha256=release["files"]["references.jsonl.gz"],
    )
    corpus.dump(data.PUBLIC / "recount.json", result)
    print(json.dumps(result), H(data.PUBLIC / "recount.json"))


if __name__ == "__main__":
    recount()
