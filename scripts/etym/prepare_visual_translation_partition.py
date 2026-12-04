"""Build the registered within-TRAIN partition and physically separate the three interfaces."""

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

from scripts.etym import visual_translation_partition as data

corpus, native, cache = data.corpus, data.native, data.cache
H, require = data.H, data.require
DOMAINS = ("tatoeba", "kaikki")
PLAN = "250be92adbcc9c12160c7fd5450a890e34a1efd30086a4e633a0d1ebe4265773"


def rank(*fields):
    return corpus.digest("|".join(fields).encode())


def upstream_rows():
    path = corpus.OUT / "preparation.json"
    require(H(path) == cache.PREPARATION_SHA256, "Wrong upstream release")
    info = json.loads(path.read_bytes())
    for name in ("train.jsonl.gz", "characters.json", "probes.json"):
        require(H(corpus.OUT / name) == info["files"][name], "Changed upstream " + name)
    return [
        r
        for r in native.read_rows(corpus.OUT / "train.jsonl.gz")
        if r["domain"] in DOMAINS
    ]


def fields(row):
    return (
        ("component", row["domain"], row["component"]),
        ("zh", row["zh_ink"]),
        ("en", row["en_ink"]),
    )


def select(rows, quota=128):
    graph = corpus.Components(len(rows))
    for i, r in enumerate(rows):
        graph.join(i, fields(r))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[graph.root(i)].append(r)
    groups = {min(r["id"] for r in rs): rs for rs in groups.values()}
    chosen = {}
    for domain in DOMAINS:
        eligible = [
            c
            for c, rs in groups.items()
            if c not in chosen and any(r["domain"] == domain for r in rs)
        ]
        eligible.sort(
            key=lambda c: (rank("visual-translation-component-v1", domain, c), c)
        )
        for c in eligible[:quota]:
            sources = {r["zh_ink"] for r in groups[c] if r["domain"] == domain}
            z = min(
                sources,
                key=lambda x: (rank("visual-translation-source-v1", domain, c, x), x),
            )
            chosen[c] = (domain, z)
    return groups, chosen


def originals(rows):
    corpus.auth(DOMAINS)
    t = json.loads(corpus.SOURCE["tatoeba"].read_bytes())
    k = {"kaikki/" + r["id"]: r for r in native.read_rows(corpus.SOURCE["kaikki"])}
    result = {}
    for row in rows:
        rid = row["id"]
        if row["domain"] == "tatoeba":
            i = int(row["address"])
            require(rid == f"tatoeba/{i}", "Tatoeba ID/address mismatch")
            en, zh = map(corpus.data.clean, t[i]["text"])
            credit = t[i]["credit"]
        else:
            record = k[rid]
            require(
                "/".join(map(str, record["loc"])) == row["address"],
                "Kaikki address mismatch",
            )
            zh, en = record["example"], record["translation"]
            credit = "English Wiktionary contributors, " + corpus.data.source_page(
                record["head"]
            )
        result[rid] = (zh, en, credit)
    return result


def read_png(raw):
    with Image.open(BytesIO(raw)) as im:
        return corpus.data.read_strip(im)


def emit(rows, pub, priv):
    groups, chosen = select(rows)
    component = {r["id"]: c for c, rs in groups.items() for r in rs}
    fit = [r for r in rows if component[r["id"]] not in chosen]
    reserved = [r for r in rows if component[r["id"]] in chosen]
    plan = corpus.OUT / "cache_plan"
    require(H(plan / "manifest.json") == PLAN, "Wrong ordered vector plan")
    for n, h in json.loads((plan / "manifest.json").read_bytes())["files"].items():
        require(H(plan / n) == h, "Wrong vector index")
    vrows = list(native.read_rows(plan / "rows.jsonl.gz"))
    require(
        [r["id"] for r in rows] == [v["id"] for v in vrows]
        and all(v["table"] == "translation" for v in vrows),
        "Unaligned cache rows",
    )
    indices = {v["id"]: v["index"] for v in vrows}
    strings = (plan / "keys.txt").read_text().splitlines()
    require(
        H(cache.DEFAULT / "translation/complete.json") == data.CACHE_SHA,
        "Wrong completed bank",
    )
    text = originals(rows)
    require(H(native.FONT) == native.FONT_HASH, "Wrong renderer font")
    chars, bank = corpus.native_palette()
    keybytes = {ch: bytes.fromhex(key) for ch, key in chars.items()}
    degree = Counter(r["zh_ink"] for r in fit)
    fit_chars = set()
    for row in rows:
        rid = row["id"]
        zh, en, _ = text[rid]
        require(
            corpus.fingerprints(zh, keybytes) == row["zh_ink"]
            and corpus.fingerprints(en, keybytes) == row["en_ink"]
            and cache.hash_text(en) == strings[indices[rid]],
            "Wrong native pair or English index",
        )
        if component[rid] not in chosen:
            fit_chars.update(zh)
            fit_chars.update(en)

    keys = sorted({chars[ch] for ch in fit_chars})
    tile_id = {key: i for i, key in enumerate(keys)}
    native.write_gzip(priv / "fit.tiles.gz", (bank[k] for k in keys))

    def fit_address(r):
        return dict(
            id=r["id"],
            domain=r["domain"],
            component=component[r["id"]],
            weight=1 / degree[r["zh_ink"]],
            teacher_index=indices[r["id"]],
        )

    corpus.json_rows(pub / "fit.ids.jsonl.gz", (fit_address(r) for r in fit))

    def fit_pairs():
        for r in fit:
            zh, en, _ = text[r["id"]]
            yield dict(
                **fit_address(r),
                zh=[tile_id[chars[c]] for c in zh],
                en=[tile_id[chars[c]] for c in en],
            )

    corpus.json_rows(priv / "fit.jsonl.gz", fit_pairs())

    refs = []
    queries = []
    credits = []
    ref_counts = Counter()
    selected_ids = set()
    with ZipFile(pub / "sources.zip", "w") as z:
        for c, (domain, ink) in chosen.items():
            links = [r for r in groups[c] if r["zh_ink"] == ink]
            source = next(r for r in links if r["domain"] == domain)
            source_text = text[source["id"]][0]
            address = "vt-" + rank("visual-translation-query-v1", ink)
            member = address + ".png"
            seq = tuple(chars[ch] for ch in source_text)
            raw = data.png(seq, bank)
            require(read_png(raw) == seq, "Source strip changed")
            z.writestr(ZipInfo(member), raw)
            queries.append(
                dict(
                    id=address,
                    domain=domain,
                    component=c,
                    zh_ink=ink,
                    png_sha256=corpus.digest(raw),
                    member=member,
                )
            )
            credit = text[source["id"]][2]
            if domain == "tatoeba":
                # The Mandarin side is the second credited sentence in this edition.
                require(" & #" in credit, "Unrecognized Tatoeba credit layout")
                credit = "Tatoeba " + credit.rsplit(" & ", 1)[1]
            credits.append(dict(id=address, domain=domain, source_credit=credit))
            ids = [r["id"] for r in links]
            selected_ids.update(ids)
            translations = [text[r][1] for r in ids]
            # Distinct row addresses are preserved even if character readings alias.
            target_keys = [tuple(chars[ch] for ch in s) for s in translations]
            for r, t in zip(links, target_keys, strict=True):
                require(read_png(data.png(t, bank)) == t, "Reference strip changed")
                ref_counts[r["domain"]] += 1
            refs.append(
                dict(
                    id=address,
                    source_text=source_text,
                    translations=translations,
                    target_keys=target_keys,
                    original_ids=ids,
                    credits=[text[r][2] for r in ids],
                    teacher_indices=[indices[r] for r in ids],
                )
            )
    with (pub / "sources.jsonl").open("wb") as f:
        f.writelines(native.line(r) for r in queries)
    with (pub / "source_credits.jsonl").open("wb") as f:
        f.writelines(native.line(r) for r in credits)
    corpus.json_rows(priv / "references.jsonl.gz", refs)

    def overlaps(field):
        return len({r[field] for r in fit} & {r[field] for r in reserved})

    intersect = {
        key: overlaps(key)
        for key in (
            "zh_ink",
            "en_ink",
            "zh_norm",
            "en_norm",
            "source_family",
            "component",
        )
    }
    intersect["domain_component"] = len(
        {(r["domain"], r["component"]) for r in fit}
        & {(r["domain"], r["component"]) for r in reserved}
    )
    require(
        not any(intersect[k] for k in ("zh_ink", "en_ink", "domain_component")),
        "Leaking split",
    )
    probes = json.loads((corpus.OUT / "probes.json").read_bytes())
    probed = {rid for d in DOMAINS for rid in probes["general"][d]} | {
        rid for pair in probes["same_head"] for rid in pair["ids"]
    }
    mixed = {c for c, rs in groups.items() if len({r["domain"] for r in rs}) > 1}
    prior = {r["id"] for r in reserved} & probed
    return dict(
        protocol_sha256=data.PROTOCOL_SHA,
        api_sha256=H(Path(data.__file__)),
        preparation_code_sha256=H(Path(__file__)),
        upstream_sha256=cache.PREPARATION_SHA256,
        source_sha256={d: corpus.HASHES[d] for d in DOMAINS},
        font_sha256=native.FONT_HASH,
        cache_plan_sha256=PLAN,
        translation_cache_sha256=data.CACHE_SHA,
        n_original=len(rows),
        n_components=len(groups),
        n_mixed_components=len(mixed),
        fit_by_domain=Counter(r["domain"] for r in fit),
        fit_rows=len(fit),
        fit_components=len(groups) - len(chosen),
        fit_distinct_zh=len(degree),
        fit_tiles=len(keys),
        reserved_components=len(chosen),
        selected_mixed=len(mixed & chosen.keys()),
        queries_by_domain=Counter(q["domain"] for q in queries),
        queries=len(queries),
        reserved_rows_by_domain=Counter(r["domain"] for r in reserved),
        reserved_rows=len(reserved),
        reference_rows_by_origin_domain=ref_counts,
        reference_links=len(selected_ids),
        references_per_query=Counter(len(r["original_ids"]) for r in refs),
        collateral_rows=len(reserved) - len(selected_ids),
        reserved_fit_overlap_counts=intersect,
        prior_teacher_probe_ids=len(probed),
        prior_probed_fit_ids=len(probed) - len(prior),
        prior_probed_reserved_ids=len(prior),
        prior_probed_query_links=len(selected_ids & probed),
        selected_components_with_prior_probe=len({component[r] for r in prior}),
        authenticated_original_pairs=len(rows),
        source_png_replays=len(queries),
        target_png_replays=len(selected_ids),
    )


def build():
    require(H(data.PROTOCOL) == data.PROTOCOL_SHA, "Protocol changed")
    rows = upstream_rows()
    require(
        len(rows) == len({r["id"] for r in rows}) == 60652,
        "Incomplete TRAIN population",
    )
    data.PRIVATE.mkdir(parents=True, exist_ok=True)
    data.PUBLIC.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        stage = Path(tmp)
        pub, priv = stage / "public", stage / "private"
        pub.mkdir()
        priv.mkdir()
        receipt = emit(rows, pub, priv)
        receipt["files"] = {
            p.name: H(p) for p in sorted([*pub.iterdir(), *priv.iterdir()])
        }
        corpus.dump(pub / "partition.json", receipt)
        outputs = [(p, data.PRIVATE / p.name) for p in sorted(priv.iterdir())]
        outputs += [
            (p, data.PUBLIC / p.name)
            for p in sorted(pub.iterdir())
            if p.name != "partition.json"
        ]
        outputs.append((pub / "partition.json", data.RECEIPT))
        for src, dest in outputs:
            require(
                not dest.exists() or H(src) == H(dest), "Release differs: " + dest.name
            )
        for src, dest in outputs:
            if not dest.exists():
                src.replace(dest)
        print(json.dumps(receipt, indent=2), H(data.RECEIPT))


if __name__ == "__main__":
    build()
