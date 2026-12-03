"""Measure registered train-only overlap and freeze a fixed qualitative reading panel."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory

from scripts.etym import duan_historical_evidence as hist
from scripts.etym import prepare_duan_commentary as data

OUT = hist.PUBLIC
WORK = data.ROOT / "artifacts/duan_kangxi"
REG_HASH = "2f407c090ec020aa3b2235984aad03704eb31e7cfce513b7e39d1c13db6fe1c0"


def training():
    src = data._bound("train.sources.jsonl.gz")
    by_index = {r["raw_row"]: r for r in data.read_rows(src)}
    refs = {r["id"]: r for r in data.references("train")}
    keys, bank = data._palette()
    links, chars = [], set()
    with gzip.open(data.SOURCE, "rb") as raw:
        for i, line in enumerate(raw):
            if i not in by_index:
                continue
            e = by_index[i]
            r = json.loads(line)
            if (e["id"], e["char"], data.split_of(e["char"])) != (
                f"duan/{r['id']}",
                r["char"],
                "train",
            ):
                raise ValueError("Unexpected roster address")
            for ink, ref in zip(e["notes"], refs[e["id"]]["notes"], strict=True):
                nid = ref["id"]
                j = int(nid.rsplit("/", 1)[1])
                if nid != ink["id"] or nid != f"{e['id']}/note/{j}":
                    raise ValueError("Changed note ordinal")
                n = r["notes"][j]
                text = data.normalize(n["note"])
                lemma = data.normalize(n["text"])
                chars.update(text + lemma)
                links.append(
                    dict(
                        id=nid,
                        head=e["char"],
                        index=ref["target"],
                        raw=n["note"],
                        text=text,
                        lemma=lemma,
                        note_keys=tuple(keys[x] for x in ink["query"]),
                        lemma_keys=tuple(keys[x] for x in e["clauses"][ref["target"]]),
                    )
                )
    codes, tiles, _, _ = data.make_palette([{"pairs": [("".join(sorted(chars)), "")]}])
    rendered = {c: hist.duan_page.tile_key(tiles[i]) for c, i in codes.items()}
    for link in links:
        for name, key in (("text", "note_keys"), ("lemma", "lemma_keys")):
            if tuple(rendered[c] for c in link[name]) != link[key]:
                raise ValueError("Training transcription and ink disagree")
    if len(links) != 9710 or len({n["id"] for n in links}) != len(links):
        raise ValueError("Wrong training population")
    return links, bank


def runs(note):
    return [
        (m.start() + piece.start(), m[0])
        for piece in hist.PIECE.finditer(note)
        if hist.explanatory(piece[0])
        for m in hist.HAN.finditer(piece[0])
    ]


def windows(parts, length):
    return {s[j : j + length] for _, s in parts for j in range(len(s) - length + 1)}


def best(units, parts, lemma):
    """Extend each non-lemma seed to its maximal ungapped exact run."""
    seeds = defaultdict(list)
    for off, t in parts:
        for j in range(len(t) - 4):
            seed = t[j : j + 5]
            if seed not in lemma:
                seeds[seed].append((off, j, t))
    winners = [None, None]
    if not seeds:
        return winners
    for k, u in enumerate(units):
        if not u.explanatory:
            continue
        for sm in hist.HAN.finditer(u.text):
            s = sm[0]
            for i in range(len(s) - 4):
                for off, j, t in seeds.get(s[i : i + 5], ()):
                    a, b, n = i, j, 5
                    while a and b and s[a - 1] == t[b - 1]:
                        a -= 1
                        b -= 1
                        n += 1
                    while a + n < len(s) and b + n < len(t) and s[a + n] == t[b + n]:
                        n += 1
                    rank = (-n, k, sm.start() + a, off + b)
                    for which in (0, 1) if u.keys is not None else (0,):
                        if winners[which] is None or rank < winners[which]:
                            winners[which] = rank
    return winners


def record(rank, units, link, original, evidence, bank):
    if rank is None:
        return None
    neg, k, s, t = rank
    n = -neg
    u = units[k]
    text = link["text"][t : t + n]
    if u.text[s : s + n] != text:
        raise ValueError("Changed text witness")
    if u.keys is not None:
        target = link["note_keys"][t : t + n]
        if tuple(u.keys[s : s + n]) != target or any(
            bank[key] != evidence.palette[key] for key in target
        ):
            raise ValueError("Changed native witness")
    return dict(
        unit=u.id,
        source=[s, s + n],
        target=[t, t + n],
        target_raw=[original[t], original[t + n - 1] + 1],
        text=text,
        pictured=u.keys is not None,
        complete_line=u.complete_line,
    )


def panel(records, links, evidence, positive):
    kind = "positive" if positive else "miss"
    seen = set()
    result = []
    by_id = {link["id"]: link for link in links}
    for r in sorted(
        records,
        key=lambda r: sha256(f"duan-kangxi-{kind}-v1|{r['id']}".encode()).digest(),
    ):
        if not r["eligible"] or bool(r["native"]) != positive or r["head"] in seen:
            continue
        seen.add(r["head"])
        link = by_id[r["id"]]
        units = evidence.lookup(r["head"])
        if positive:
            u = next(u for u in units if u.id == r["native"]["unit"])
        else:
            q = windows(runs(link["text"]), 3) - windows([(0, link["lemma"])], 3)
            # Only residual, renderable evidence in source order. A zero
            # trigram score ties all candidates and picks the first one.
            u = max(
                (u for u in units if u.keys and u.explanatory),
                key=lambda u: len(q & windows(runs(u.text), 3)),
                default=None,
            )
        result.append(
            dict(
                id=r["id"],
                head=r["head"],
                lemma=link["lemma"],
                note=link["text"],
                witness=r["native"],
                unit=u.id if u else None,
                passage=u.text if u else "",
                context=u.context if u else "",
            )
        )
        if len(result) == (32 if positive else 12):
            break
    return result


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU")
    if (
        data.hashfile(hist.REG) != REG_HASH
        or data.hashfile(data.SOURCE) != data.SOURCE_HASH
    ):
        raise ValueError("Changed source or registration")
    links, bank = training()
    heads = list(dict.fromkeys(link["head"] for link in links))
    next_head = dict(zip(heads, heads[1:] + heads[:1], strict=True))
    ev = hist.Evidence(heads)
    records = []
    sets = defaultdict(set)
    counts = Counter()
    for link in links:
        h = link["head"]
        d = next_head[h]
        p = runs(link["text"])
        eligible = any(len(s) >= 2 for _, s in p)
        src = ev.lookup(h)
        foreign = ev.lookup(d)
        original = [i for i, c in enumerate(link["raw"]) if not c.isspace()]
        r = dict(
            id=link["id"],
            head=h,
            index=link["index"],
            donor=d,
            eligible=eligible,
            has_source=bool(src),
            has_renderable=any(u.keys is not None for u in src),
            has_five=any(len(s) >= 5 for _, s in p),
            lemma_echo=any(g in link["lemma"] for g in windows(p, 5)),
        )
        for units, col in ((src, ""), (foreign, "exchanged_")):
            for field, hit in zip(
                ("text", "native"), best(units, p, link["lemma"]), strict=True
            ):
                r[col + field] = record(hit, units, link, original, ev, bank)
        for key in (
            "eligible",
            "has_source",
            "has_renderable",
            "has_five",
            "lemma_echo",
            "text",
            "native",
            "exchanged_text",
            "exchanged_native",
        ):
            if r[key]:
                counts[key] += 1
                sets[key].add(h)
        # Independent boolean recount using sets rather than maximal-run extension.
        probe = windows(p, 5) - windows([(0, link["lemma"])], 5)
        for units, prefix in ((src, ""), (foreign, "exchanged_")):
            found = [False, False]
            for u in units:
                if u.explanatory and probe.intersection(
                    windows([(0, g[0]) for g in hist.HAN.finditer(u.text)], 5)
                ):
                    found[0] = True
                    found[1] |= u.keys is not None
            if found != [bool(r[prefix + k]) for k in ("text", "native")]:
                raise ValueError("Independent five-graph recount disagrees")
        records.append(r)
    unique = Counter()
    for h in heads:
        units = ev.lookup(h)
        unique["units"] += len(units)
        unique["renderable_units"] += sum(u.keys is not None for u in units)
        unique["complete_line"] += sum(u.complete_line for u in units)
        unique["length_split"] += sum(u.length_split for u in units)
        unique["renderable_complete_line"] += sum(
            u.complete_line and u.keys is not None for u in units
        )
    paired = Counter(
        f"{int(bool(r['native']))}{int(bool(r['exchanged_native']))}"
        for r in records
        if r["eligible"]
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        ledger = stage / "train.jsonl.gz"
        data.write_gzip(ledger, map(data.line, records))
        panels = {
            k: panel(records, links, ev, k == "positive") for k in ("positive", "miss")
        }
        ppath = WORK / "training_review_packet.json"
        ppath.write_text(json.dumps(panels, ensure_ascii=False, indent=2) + "\n")
        binding_files = [
            hist.REG,
            hist.MANIFEST,
            Path(hist.__file__),
            Path(__file__).resolve(),
            data.SOURCE,
            data.RECEIPT,
            data._bound("train.sources.jsonl.gz"),
            data._bound("train.references.jsonl.gz"),
            data._bound("palette.bin.gz"),
            Path(data.__file__),
            Path(hist.duan_page.__file__),
        ]
        result = dict(
            notes=len(links),
            independently_recounted_conditions=len(records) * 4,
            headwords=len(heads),
            counts=counts,
            heads={k: len(v) for k, v in sets.items()},
            eligible_matched_original_exchanged=paired,
            train_headword_units=unique,
            edition=ev.counts,
            panel_ids={k: [r["id"] for r in part] for k, part in panels.items()},
            training_review_packet_sha256=data.hashfile(ppath),
            ledger_sha256=data.hashfile(ledger),
            bindings={
                str(path.relative_to(data.ROOT)): data.hashfile(path)
                for path in binding_files
            },
            font_sha256=data.FONT_HASH,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        dest = stage / "coverage.json"
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        ledger.replace(OUT / ledger.name)
        dest.replace(OUT / dest.name)
    print(json.dumps(dict(counts=counts, heads=result["heads"], paired=paired)))


if __name__ == "__main__":
    main()
