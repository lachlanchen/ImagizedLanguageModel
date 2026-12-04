"""Reserve fresh credited Tatoeba direct translations by full component isolation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import bz2
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile, ZipInfo

from opencc import OpenCC

from scripts.etym import fresh_translation_sources as data
from scripts.etym import prepare_visual_translation_partition as previous

corpus, H, require = data.corpus, data.H, data.require
native = corpus.data.native
ROOT = corpus.ROOT
RAW = data.PRIVATE / "upstream"
LINK = "cmn-eng_links.tsv.bz2"
PINS = {
    LINK: "9230a95b6f3e97075f26936bd27a1fb28a4c29a07e3cdfd909931d551eb071a6",
    "cmn_sentences_detailed.tsv.bz2": "a947161d29540c1fc4e0aa06f8444fbdbf28b4899a09217159fadec3a9c2f264",
    "eng_sentences_detailed.tsv.bz2": "a81306a6c9b2c69735604f55b1118a4eb578d6c08f3e8863eb00332235bd6f33",
    "cmn_sentences_base.tsv.bz2": "bf55299c69ee3f07faa48473828f38033252c1b2284d9613715df5d59006da3b",
    "eng_sentences_base.tsv.bz2": "8ff6d2fa1eacac09ebdb2fe09339c0f9959b322c3f95918455ed165bad05cfc0",
}
MANY = ROOT / "data/raw/tatoeba_cmn/cmn-eng.zip"
MANY_SHA = "d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106"
PART_SHA = "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0"
END = re.compile(r"""[.?!。！？…][」』】〕）)\]"'”’》〉]*$""")
WORDS = re.compile("[A-Za-z]+")
DOM = "tatoeba"


def h(text):
    return corpus.digest(text.encode())


def lines(name):
    with bz2.open(RAW / name, "rt", encoding="utf8", newline="") as f:
        for line in f:
            yield line.rstrip("\r\n").split("\t")


@dataclass(slots=True)
class Sentence:
    text: str
    author: str
    created: str


def official():
    links = [tuple(map(int, r)) for r in lines(LINK)]
    require(len(links) == len(set(links)), "Duplicate official link")
    zh, en = map(set, zip(*links))
    require(not zh & en, "Sentence ID shared by two languages")
    records = {}
    bases = {}
    for lang, wanted in [("cmn", zh), ("eng", en)]:
        for row in lines(lang + "_sentences_detailed.tsv.bz2"):
            require(len(row) == 6, "Unexpected detailed TSV width")
            i = int(row[0])
            if i in wanted:
                require(i not in records and row[1] == lang, "Ambiguous official ID")
                records[i] = Sentence(corpus.data.clean(row[2]), row[3], row[4])
        for rid, parent in lines(lang + "_sentences_base.tsv.bz2"):
            if parent not in (r"\N", "0", ""):
                bases[int(rid)] = int(parent)
            elif int(rid) in wanted and parent == "0":
                bases[int(rid)] = 0
    return links, records, bases


def ancestor(i, bases, cache):
    path = {}
    j = i
    while j not in cache and bases.get(j, 0) > 0 and j not in path:
        path[j] = len(path)
        j = bases[j]
    if j in path:
        root = min(list(path)[path[j] :])
    else:
        root = cache.get(j, j)
    for k in path:
        cache[k] = root
    return root


class Union:
    def __init__(self):
        self.p = {}

    def root(self, i):
        v = self.p.setdefault(i, i)
        while self.p[v] != v:
            self.p[v] = self.p[self.p[v]]
            v = self.p[v]
        self.p[i] = v
        return v

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.p[max(a, b)] = min(a, b)


def history():
    require(
        H(MANY) == MANY_SHA and H(previous.data.RECEIPT) == PART_SHA,
        "Wrong historical partition",
    )
    records = []
    authors = {}
    with ZipFile(MANY) as z:
        for row in z.read("cmn.txt").decode("utf-8-sig").splitlines():
            en, zh, credit = row.split("\t")
            ids = re.findall(r"#(\d+)\s*\(", credit)
            require(len(ids) == 2, "Unresolved ManyThings sentence IDs")
            eid, zid = map(int, ids)
            records.append(
                (
                    "complete_manythings",
                    corpus.data.clean(zh),
                    corpus.data.clean(en),
                    zid,
                    eid,
                )
            )
            authors[credit] = (zid, eid)
    rows = previous.upstream_rows()
    texts = previous.originals(rows)
    info = json.loads(previous.data.RECEIPT.read_bytes())
    for n in ("sources.jsonl", "fit.ids.jsonl.gz"):
        require(
            H(previous.data.PUBLIC / n) == info["files"][n], "Changed previous roster"
        )
    fit = {r["id"] for r in native.read_rows(previous.data.PUBLIC / "fit.ids.jsonl.gz")}
    selected = {
        r["zh_ink"]
        for r in map(
            json.loads,
            (previous.data.PUBLIC / "sources.jsonl").read_bytes().splitlines(),
        )
    }
    for r in rows:
        rid = r["id"]
        zone = (
            "bilingual_fit"
            if rid in fit
            else "old_reserved_query_links"
            if r["zh_ink"] in selected
            else "old_reserved_collateral"
        )
        zh, en, credit = texts[rid]
        zid, eid = authors[credit] if r["domain"] == "tatoeba" else (None, None)
        records.append((zone, zh, en, zid, eid))
    return records, rows


def surfaces(zh, en):
    zh = sorted(zh)
    chars = {c for text in (*zh, *en) for c in text}
    require(H(native.FONT) == native.FONT_HASH, "Changed native font")
    cmap, bank, _ = corpus.data.charset_bank(chars)
    charbytes = {ch: bytes.fromhex(k) for ch, k in cmap.items()}

    def base(text):
        fields = {"literal": h(text)} if text else {}
        if text and all(c in cmap for c in text):
            fields["ink"] = corpus.fingerprints(text, charbytes)
        return fields

    norms = [unicodedata.normalize("NFKC", s).casefold() for s in zh]
    forms = {}
    for rule, tag in [
        ("Traditional-Simplified", "simple"),
        ("Simplified-Traditional", "traditional"),
    ]:
        result = (
            subprocess.run(
                ["uconv", "-x", rule],
                input=("\n".join(norms) + "\n").encode(),
                stdout=subprocess.PIPE,
                check=True,
            )
            .stdout.decode()
            .split("\n")
        )
        require(
            len(result) == len(zh) + 1 and result[-1] == "",
            "Unaligned ICU normalization",
        )
        forms[tag] = [corpus.english_key(s) for s in result[:-1]]
    opencc = OpenCC("t2s")
    forms["opencc"] = [corpus.english_key(opencc.convert(s)) for s in norms]
    zf = {}
    for i, s in enumerate(zh):
        zf[s] = base(s) | {k: h(v[i]) for k, v in forms.items() if v[i]}
    ef = {}
    for s in en:
        norm = corpus.english_key(s)
        ef[s] = base(s) | ({"norm": h(norm)} if norm else {})
    return zf, ef, cmap, bank


def inputs_for_selection():
    links, rec, bases = official()
    old, earlier = history()
    zs = {z for z, e in links}
    es = {e for z, e in links}
    zf, ef, cmap, bank = surfaces(
        {rec[z].text for z in zs if z in rec} | {x[1] for x in old},
        {rec[e].text for e in es if e in rec} | {x[2] for x in old},
    )
    parent_cache = {}
    anc = {i: ancestor(i, bases, parent_cache) for i in zs | es}
    past = defaultdict(lambda: defaultdict(set))
    for zone, zh, en, zid, eid in old:
        for lang, fac, ident in [("cmn", zf[zh], zid), ("eng", ef[en], eid)]:
            for key, val in fac.items():
                past[zone][lang + "_" + key].add(val)
            if ident is not None:
                past[zone][lang + "_id"].add(ident)
                past[zone]["any_base_family"].add(ancestor(ident, bases, parent_cache))
    # Verify the original native and normalized side definitions for every old bilingual pair.
    for (_, zh, en, _, _), r in zip(old[-len(earlier) :], earlier, strict=True):
        require(
            zf[zh]["ink"] == r["zh_ink"]
            and zf[zh]["simple"] == r["zh_norm"]
            and ef[en]["ink"] == r["en_ink"]
            and ef[en]["norm"] == r["en_norm"],
            "Historical fingerprint mismatch",
        )
    for r in native.read_rows(corpus.OUT / "train.jsonl.gz"):
        if r["domain"] == "paws":
            for k, up in [
                ("cmn_ink", "zh_ink"),
                ("cmn_simple", "zh_norm"),
                ("eng_ink", "en_ink"),
                ("eng_norm", "en_norm"),
            ]:
                past["prior_paws_fingerprints"][k].add(r[up])

    graph = Union()
    seen = {}
    for z, e in links:
        graph.join(z, e)
    flags = {}
    for lang, ids, table in [("cmn", zs, zf), ("eng", es, ef)]:
        for i in ids:
            entries = {lang + "_id": i, "any_base_family": anc[i]}
            if i in rec:
                entries.update(
                    {lang + "_" + k: v for k, v in table[rec[i].text].items()}
                )
            for k, v in entries.items():
                peer = seen.setdefault((k, v), i)
                graph.join(i, peer)
            flags[i] = {
                zone: [k for k, v in entries.items() if v in keys.get(k, ())]
                for zone, keys in past.items()
            }
    # Use minimum CMN sentence ID (independent of union root and bilingual link order).
    names = {}
    for z in zs:
        root = graph.root(z)
        names[root] = min(z, names.get(root, z))
    comp = {i: names[graph.root(i)] for i in zs | es}
    blocks = defaultdict(set)
    count = {zone: Counter() for zone in past}
    for z, e in links:
        for zone in past:
            keys = set(flags[z][zone]) | set(flags[e][zone])
            if keys:
                blocks[zone].add(comp[z])
                count[zone]["any_direct"] += 1
                count[zone].update(keys)
    denied = set().union(*blocks.values())
    overlap = {
        zone: dict(
            direct_link_hits=count[zone],
            components=len(blocks[zone]),
            links_in_these_components=sum(comp[z] in blocks[zone] for z, e in links),
        )
        for zone in past
    }
    return (
        links,
        rec,
        bases,
        zf,
        ef,
        cmap,
        bank,
        comp,
        denied,
        flags,
        dict(
            official_direct_links=len(links),
            mandarin_ids=len(zs),
            english_ids=len(es),
            missing_linked_ids=len((zs | es) - rec.keys()),
            linked_components=len(names),
            old_rows=Counter(x[0] for x in old),
            historical_blocking=overlap,
            vetoed_components=len(denied),
            vetoed_links=sum(comp[z] in denied for z, e in links),
            vetted_bilingual_native_and_normalized_rows=len(earlier),
            remaining_components=len(names) - len(denied),
        ),
    )


def why_zh(r, fac):
    if r is None:
        return "missing_record"
    if r.author in ("", r"\N"):
        return "missing_account"
    if not 4 <= len(r.text) <= 256:
        return "length"
    if len(corpus.data.HAN.findall(r.text)) < 2:
        return "insufficient_han"
    if not END.search(r.text):
        return "not_sentence_terminated"
    if "ink" not in fac:
        return "missing_glyph"
    return "eligible"


def why_en(r, fac):
    if r is None:
        return "missing_record"
    if r.author in ("", r"\N"):
        return "missing_account"
    if not WORDS.search(r.text) or corpus.data.HAN.search(r.text):
        return "script"
    if "ink" not in fac:
        return "missing_glyph"
    return "eligible"


def split_quartiles(rows):
    q, k = divmod(len(rows), 4)
    start = 0
    for j in range(4):
        stop = start + q + (j < k)
        yield rows[start:stop]
        start = stop


def pick(representatives, limit):
    selected = []
    for tier in (1, 2, 3):
        pool = sorted(
            (r for r in representatives if r["tier"] == tier),
            key=lambda r: (r["length"], r["component"]),
        )
        take = min(len(pool), limit - len(selected))
        q, k = divmod(take, 4)
        for j, part in enumerate(split_quartiles(pool)):
            part.sort(
                key=lambda r: (
                    h("fresh-translation-component-v1|" + str(r["component"])),
                    r["component"],
                )
            )
            selected.extend(dict(r, quartile=j + 1) for r in part[: q + (j < k)])
    return selected


def select(links, rec, bases, zf, ef, comp, denied):
    adjacency = defaultdict(list)
    for z, e in links:
        adjacency[z].append(e)
    eligible = {}
    zstats = Counter()
    estats = Counter()
    for z, es in adjacency.items():
        c = comp[z]
        if c in denied:
            continue
        r = rec.get(z)
        reason = why_zh(r, zf[r.text] if r else {})
        zstats[reason] += 1
        if reason != "eligible":
            continue
        alts = []
        for e in sorted(es):
            en = rec.get(e)
            ok = why_en(en, ef[en.text] if en else {})
            estats[ok] += 1
            if ok == "eligible":
                alts.append(e)
        full = [
            e
            for e in alts
            if len(WORDS.findall(rec[e].text)) >= 2 and END.search(rec[e].text)
        ]
        if not full:
            zstats["no_complete_credited_english"] += 1
            continue
        outgoing = any(bases.get(e) == z for e in alts)
        tier = 1 if outgoing and bases.get(z) == 0 else 2 if outgoing else 3
        rank = (tier, h("fresh-translation-source-v1|" + str(z)), z)
        if c not in eligible or rank < eligible[c][0]:
            eligible[c] = (
                rank,
                dict(z=z, alts=alts, component=c, tier=tier, length=len(r.text)),
            )
    reps = [r for rank, r in eligible.values()]
    return (
        pick(reps, 128),
        adjacency,
        dict(
            mandarin_screen=zstats,
            english_edge_screen=estats,
            eligible_components_per_best_tier=Counter(r["tier"] for r in reps),
        ),
    )


def build():
    require(H(data.PROTO) == data.PROTO_SHA, "Protocol mismatch")
    for n, digest in PINS.items():
        require(H(RAW / n) == digest, "Changed official export " + n)
    links, rec, bases, zf, ef, cmap, bank, comp, deny, flags, stats = (
        inputs_for_selection()
    )
    selected, adj, s = select(links, rec, bases, zf, ef, comp, deny)
    stats.update(s)
    rows = []
    refs = []
    credits = []
    all_z = []
    all_en = []
    target_lens = []
    missing = Counter()
    directions = Counter()
    require(
        len({r["component"] for r in selected}) == len(selected), "Repeated component"
    )
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        d = Path(tmp)
        with ZipFile(d / "sources.zip", "w") as public, ZipFile(
            d / "english_pngs.zip", "w"
        ) as private:
            for r in selected:
                z = r["z"]
                src = rec[z]
                qid = "ft-" + h("fresh-translation-query-v1|" + str(z))
                p = data.upstream.png(tuple(cmap[ch] for ch in src.text), bank)
                member = qid + ".png"
                public.writestr(ZipInfo(member), p)
                rows.append(
                    dict(
                        id=qid,
                        domain=DOM,
                        component="tatoeba-cmn-" + str(r["component"]),
                        zh_ink=zf[src.text]["ink"],
                        png_sha256=corpus.digest(p),
                        member=member,
                        source_text=src.text,
                    )
                )
                credits.append(
                    dict(
                        id=qid,
                        source_id=z,
                        contributor=src.author,
                        source_url=f"https://tatoeba.org/en/sentences/show/{z}",
                        date_added=src.created,
                        length_quartile=r["quartile"],
                    )
                )
                alternatives = []
                for e in r["alts"]:
                    en = rec[e]
                    raw = data.upstream.png(tuple(cmap[ch] for ch in en.text), bank)
                    sha = corpus.digest(raw)
                    if sha + ".png" not in private.NameToInfo:
                        private.writestr(ZipInfo(sha + ".png"), raw)
                    direct = (
                        "english_based_on_mandarin"
                        if bases.get(e) == z
                        else "mandarin_based_on_english"
                        if bases.get(z) == e
                        else "direct_link_only_or_other_base"
                    )
                    directions[direct] += 1
                    alternatives.append(
                        dict(
                            sentence_id=e,
                            text=en.text,
                            en_ink=ef[en.text]["ink"],
                            png_sha256=sha,
                            credit=f"Tatoeba sentence #{e} ({en.author}), CC BY 2.0 FR",
                            date_added=en.created,
                            english_base=bases.get(e),
                            direction=direct,
                        )
                    )
                    require(
                        comp[e] == r["component"] and not any(flags[e].values()),
                        "English history overlap",
                    )
                    target_lens.append(len(en.text))
                    all_en.append(e)
                require(
                    not any(flags[z].values()) and r["component"] not in deny,
                    "Mandarin history overlap",
                )
                all_z.append(z)
                for e in set(adj[z]) - set(r["alts"]):
                    absent = rec.get(e)
                    missing[why_en(absent, ef[absent.text] if absent else {})] += 1
                refs.append(
                    dict(
                        id=qid,
                        source_id=z,
                        source_base=bases.get(z),
                        tier=r["tier"],
                        alternatives=alternatives,
                    )
                )
        with (d / "sources.jsonl").open("wb") as f:
            f.writelines(native.line(r) for r in rows)
        with (d / "source_credits.jsonl").open("wb") as f:
            f.writelines(native.line(r) for r in credits)
        corpus.json_rows(d / "references.jsonl.gz", refs)
        stats.update(
            queries=len(selected),
            shortfall=128 - len(selected),
            selection_tiers=Counter(r["tier"] for r in selected),
            selected_quartiles=Counter(r["quartile"] for r in selected),
            mandarin_cells=[
                min((r["length"] for r in selected), default=None),
                max((r["length"] for r in selected), default=None),
            ],
            quartile_ranges={
                str(j): [min(a), max(a)]
                for j in range(1, 5)
                if (a := [r["length"] for r in selected if r["quartile"] == j])
            },
            selected_references=len(all_en),
            distinct_english_ids=len(set(all_en)),
            selected_alternatives_counts=Counter(len(r["alts"]) for r in selected),
            skipped_alternatives=missing,
            english_cells=[
                min(target_lens, default=None),
                max(target_lens, default=None),
            ],
            english_targets_over_192=sum(x > 192 for x in target_lens),
            sources_with_all_targets_over_192=sum(
                all(len(rec[e].text) > 192 for e in r["alts"]) for r in selected
            ),
            mandarin_contributors=len({rec[z].author for z in all_z}),
            english_contributors=len({rec[e].author for e in all_en}),
            mandarin_created_after_old_snapshot=sum(
                rec[z].created[:10] > "2026-02-13" and rec[z].created[:4].isdigit()
                for z in all_z
            ),
            direction_counts=directions,
            selected_component_overlaps=0,
            selected_direct_side_overlaps=0,
        )
        info = dict(
            protocol_sha256=data.PROTO_SHA,
            api_sha256=H(Path(data.__file__)),
            builder_sha256=H(Path(__file__)),
            prior_partition_sha256=PART_SHA,
            prior_manythings_sha256=MANY_SHA,
            bilingual_preparation_sha256=data.upstream.cache.PREPARATION_SHA256,
            official_files=PINS,
            font_sha256=native.FONT_HASH,
            stats=stats,
            files={f.name: H(f) for f in sorted(d.iterdir())},
        )
        corpus.dump(d / "preparation.json", info)
        for dest, names in [
            (data.PRIVATE, ["references.jsonl.gz", "english_pngs.zip"]),
            (
                data.PUBLIC,
                [
                    "sources.jsonl",
                    "source_credits.jsonl",
                    "sources.zip",
                    "preparation.json",
                ],
            ),
        ]:
            dest.mkdir(parents=True, exist_ok=True)
            for name in names:
                path = dest / name
                require(
                    not path.exists() or H(path) == H(d / name),
                    "Different existing release",
                )
                if not path.exists():
                    (d / name).replace(path)
    print(
        "Source cohort",
        len(selected),
        "references",
        len(all_en),
        "seal",
        H(data.RECEIPT),
        flush=True,
    )


if __name__ == "__main__":
    build()
