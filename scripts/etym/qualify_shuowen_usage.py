"""Qualify work-attributed usage spans in the original Xu entry and pictured CODH head."""

from collections import Counter
import gzip
import json
import os
import time
from pathlib import Path
import re
import tarfile


from ilm.seal_gloss import canonical_sha, short_gloss
from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as data

OUT = Path("references/evidence/shuowen_usage_source")
PRIVATE = Path("artifacts/shuowen_usage_source")
WORKS = "詩 詩經 書 尚書 周書 逸周書 易 周易 春秋 春秋傳 春秋左氏傳 左傳 公羊傳 穀梁傳 周禮 禮記 儀禮 論語 孟子 國語 孝經 楚辭 離騷".split()
TITLES = "|".join(sorted(WORKS, key=len, reverse=True))
CITE = re.compile(
    rf"(?:《(?P<bracket>{TITLES})》|(?<![^。；，：！？])(?P<bare>{TITLES}))[曰云][：:]?"
)
HAN = re.compile(r"[〇㐀-䶿一-鿿\U00020000-\U000323af]")
STOP = set("之其而以于於乎也矣哉焉兮者所曰云乃則且夫惟維即耳")
QUOTES = {"“": "”", "「": "」", "『": "』"}
PUNCT = set("，、。；！？：,.!?;:")
META = ("謂之", "之謂", "讀若", "讀如", "一曰", "訓為", "訓爲", "猶言")
TAR = Path("artifacts/shuowen_codh_source/shuowen-6553a350.tgz")
TAR_PIN = "5e889134c91ffc7881af01202a975ae26cf26cf69befd5cc171cfcf82aa4011c"
PROTOCOL = Path("references/shuowen_usage_source_protocol.md")
PROTOCOL_PIN = "108ed63a0f5736ce440948384d19f279f2a3f812ba9b36e26816288b593ae6a1"


def hash_text(text):
    return codh.digest(text.encode())


def save_rows(path, rows):
    path.write_bytes(
        gzip.compress(b"".join(codh.dump(r) + b"\n" for r in rows), mtime=0)
    )


def quotations(head, text, failures):
    opening, stop, tail = text.partition("。")
    if not stop or not HAN.fullmatch(head):
        failures["unusable_entry"] += 1
        return
    han_opening = "".join(HAN.findall(opening)).removesuffix("也")
    if not han_opening or any(c in opening for c in "曰云从從《》“”「」『』"):
        failures["unusable_opening"] += 1
        return
    for m in CITE.finditer(tail):
        prefix = tail[: m.start()]
        if any(prefix.count(op) > prefix.count(cl) for op, cl in QUOTES.items()):
            failures["nested_attribution"] += 1
            continue
        j = m.end()
        if tail[j : j + 1] not in QUOTES:
            failures["no_open_quote"] += 1
            continue
        end = tail.find(QUOTES[tail[j]], j + 1)
        body = tail[j + 1 : end] if end >= 0 else ""
        if not body or any(not HAN.fullmatch(c) and c not in PUNCT for c in body):
            failures["unclosed_nested_or_nonstandard"] += 1
            continue
        if any(term in body for term in META):
            failures["reading_or_gloss_formula"] += 1
            continue
        if body.count(head) != 1:
            failures["head_count_other_than_one"] += 1
            continue
        left, right = ("".join(HAN.findall(s)) for s in body.split(head))
        if sum(c not in STOP for c in left + right) < 2:
            failures["short_after_masking"] += 1
            continue
        if han_opening in left + right:
            failures["visible_opening"] += 1
            continue
        lo = len(opening) + 1
        yield dict(
            work=m["bracket"] or m["bare"],
            attribution_start=lo + m.start(),
            start=lo + j + 1,
            end=lo + end,
            head_offset=lo + j + 1 + body.index(head),
            quote=body,
            masked=left + "□" + right,
            opening=opening,
            opening_content=han_opening,
        )


def original_members(entries):
    codh.checked_file(TAR, TAR_PIN)
    index = {}
    with tarfile.open(TAR, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"[^/]+/data/(\d+)\.json", member.name)
            if not match or not member.isfile():
                continue
            blob = archive.extractfile(member).read()
            record = json.loads(blob)
            key = record["id"]
            row = entries[key]
            codh.check(
                key not in index
                and key == int(match[1])
                and (row["char"], row["text"], row["radical"])
                == (
                    record["wordhead"],
                    record.get("explanation") or "",
                    record["radical"],
                ),
                member.name,
            )
            index[key] = member.name, codh.digest(blob)
    codh.check(index.keys() == entries.keys(), "Incomplete original Xu addresses")
    return index


def families_for(crops, entries):
    f = data.Families()
    for e in entries.values():
        f.key(e["char"])
        for v in e.get("variants", []):
            if v.get("char"):
                f.connect(e["char"], v["char"])
    native, canon = {}, {}
    with codh.crop_archive() as load:
        for c in crops:
            head = c["head"]
            canonical = canonical_sha(load(c["id"]))
            f.connect(head, canon.setdefault(canonical, head))
            f.connect(head, native.setdefault(c["pixel_sha256"], head))
    return lambda c: hash_text("shuowen-seal-gloss-v1|" + f.key(c))


def old_families(family):
    d = Path("references/evidence/duan_commentary")
    codh.checked_file(
        d / "preparation.json",
        "10a432c8d8a15eda84add8adab0b73080275ee5c9bb58376ceaa76c39f09a1fa",
    )
    p = json.loads((d / "preparation.json").read_bytes())
    sets = {}
    for s in ("train", "dev", "test", "demo"):
        path = d / (s + ".sources.jsonl.gz")
        codh.checked_file(path, p["files"][path.name])
        sets["duan_" + s] = {family(r["char"]) for r in data.read_jsonl(path)}
    d = Path("references/evidence/classical_evidence_assessment")
    path = d / "sources.jsonl.gz"
    codh.checked_file(
        path, "dd823854ef48b41f57ffea96b062174d5a030f7f85f75d06272c2f4ac21f5aae"
    )
    sets["historical_reservation"] = {
        family(r["headword"]) for r in data.read_jsonl(path)
    }
    path = Path("models/seal_gloss_reader/dictionary.json.gz")
    codh.checked_file(
        path.parent / "fit.json",
        "7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881",
    )
    codh.checked_file(
        path, json.loads((path.parent / "fit.json").read_bytes())["files"][path.name]
    )
    with gzip.open(path) as f:
        published = json.load(f)
    sets["dictionary_entries"] = {family(c) for c in published["entries"]}
    # Gallery members expose spellings even if a particular head lacks an opening.
    sets["gallery_heads"] = {family(r["head"]) for r in published["rows"]}
    return sets


def page_cache():
    result = {}
    codh.checked_file(
        codh.PUBLIC / "page_audit.json",
        "e6d75cad5f956c27ab054680a31556019c38c340260206ca49866dd0257a1a82",
    )
    for r in json.loads((codh.PUBLIC / "page_audit.json").read_bytes())["cases"]:
        name = r["source_image"]
        result[name] = (
            Path("artifacts/shuowen_codh_source/page_audit") / (name + ".jpg"),
            r["page_sha256"],
        )
    for name, pin in {
        "TE00039_0192_1": "5eb57abeb910f04b06de49033730ad1b06a849fa1819cfdc67a42326a07a96b2",
        "TE00039_0344_1": "0934bb5b6a77a67c80e8193e8540e7b9a9c14651f28a0996457fe0ef5ed9de96",
    }.items():
        path = Path("artifacts/seal_gloss_meaning_source") / (name + ".jpg")
        result[name] = (
            path,
            pin,
        )
    for path, pin in result.values():
        codh.checked_file(path, pin)
    return result


def aggregate(rows):
    first = list({r["id"]: r for r in reversed(rows)}.values())
    contrast = {
        a["group"]
        for a in first
        if any(
            a["group"] != b["group"]
            and a["radical"] == b["radical"]
            and a["opening_content"] != b["opening_content"]
            and a["masked"] != b["masked"]
            for b in first
        )
    }
    return dict(
        spans=len(rows),
        heads=len(first),
        families=len({r["group"] for r in first}),
        representative_contexts=len({r["masked"] for r in first}),
        all_contexts=len({r["masked"] for r in rows}),
        contrast_families=len(contrast),
        original_short_families=len({r["group"] for r in first if r["original_short"]}),
        works=dict(Counter(r["work"] for r in rows)),
    )


def main():
    started = time.perf_counter()
    codh.checked_file(PROTOCOL, PROTOCOL_PIN)
    codh.checked_file(
        data.RECEIPT, "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5"
    )
    crops = list(codh.sources())
    entries = {e["id"]: e for e in codh.xu_entries()}
    originals = original_members(entries)
    family = families_for(crops, entries)
    exposed = old_families(family)
    roster = {
        r["id"]: r
        for s in ("fit", "dev", "test")
        for r in (data.train() if s == "fit" else data.inputs(s))
    }
    groups = {r["group"] for r in roster.values()}
    failures, denominators = Counter(), Counter()
    rows = []
    for c in crops:
        if c["tier"] != "primary_candidate":
            continue
        e = entries[c["xu_ids"][0]]
        g = family(c["head"])
        prior = roster.get(c["id"])
        s = (
            prior["split"]
            if prior
            else ("extra_enrolled_relative" if g in groups else "extra")
        )
        if prior:
            codh.check(
                g == prior["group"] and c["jpeg_sha256"] == prior["source"],
                "Different original population",
            )
        denominators[s] += 1
        for q in quotations(c["head"], e["text"], failures):
            codh.check(
                e["text"][q["start"] : q["end"]] == q["quote"]
                and e["text"][q["head_offset"]] == e["char"] == c["head"],
                "Detached usage",
            )
            rows.append(
                dict(
                    id=c["id"],
                    group=g,
                    split=s,
                    head=c["head"],
                    radical=e["radical"],
                    xu_id=e["id"],
                    member=originals[e["id"]][0],
                    member_sha256=originals[e["id"]][1],
                    source_sha256=c["jpeg_sha256"],
                    coordinate_row=c["row"],
                    page=c["source_image"],
                    source_url=c["source_url"],
                    xywh=[c[k] for k in ("x", "y", "width", "height")],
                    original_short=short_gloss(e["text"]) is not None,
                    earlier=sorted(k for k, v in exposed.items() if g in v),
                    **q,
                )
            )
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    save_rows(PRIVATE / "qualifying.jsonl.gz", rows)
    public = []
    for row in rows:
        pub = dict(row)
        for key in ("head", "opening", "opening_content", "radical", "masked", "quote"):
            pub[key + "_sha256"] = hash_text(pub.pop(key))
        public.append(pub)
    save_rows(OUT / "addresses.jsonl.gz", public)
    cache = page_cache()
    eligible = [r for r in rows if r["page"] in cache]
    ranks = sorted(
        eligible,
        key=lambda r: (
            hash_text(f"shuowen-usage-page-v1|{r['id']}|{r['start']}"),
            r["id"],
            r["start"],
        ),
    )
    sample, seen = [], set()
    for r in ranks:
        if r["page"] not in seen and len(sample) < 8:
            sample.append(r)
            seen.add(r["page"])
    save_rows(PRIVATE / "page_sample.jsonl.gz", sample)
    strata = {s: aggregate([r for r in rows if r["split"] == s]) for s in denominators}
    extra = [r for r in rows if r["split"] == "extra"]
    stats = dict(
        protocol_sha256=PROTOCOL_PIN,
        original_archive_sha256=TAR_PIN,
        xu_sha256=codh.XU_SHA,
        crop_archive_sha256=codh.ZIP_SHA,
        prep_sha256=codh.PREPARATION_SHA,
        code_sha256=codh.file_hash(Path(__file__)),
        original_entries=len(entries),
        crop_rows=len(crops),
        candidate_heads=denominators,
        counts=strata,
        dispositions=failures,
        extra_outside_all_listed=aggregate([r for r in extra if not r["earlier"]]),
        extra_by_exposure={
            k: len({r["group"] for r in extra if k in r["earlier"]}) for k in exposed
        },
        local_pages=len(cache),
        eligible_cached_spans=len(eligible),
        eligible_cached_pages=len({r["page"] for r in eligible}),
        page_sample=[
            dict(
                id=r["id"],
                xu_id=r["xu_id"],
                quote_start=r["start"],
                page=r["page"],
                page_sha256=cache[r["page"]][1],
            )
            for r in sample
        ],
        addresses_sha256=codh.file_hash(OUT / "addresses.jsonl.gz"),
        private_sha256=codh.file_hash(PRIVATE / "qualifying.jsonl.gz"),
    )
    stats["enrollment_gate"] = all(
        strata[s]["families"] >= n for s, n in (("fit", 200), ("dev", 24), ("test", 24))
    )
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    stats["resources"] = dict(
        seconds=time.perf_counter() - started,
        affinity=sorted(os.sched_getaffinity(0)),
        cgroup={
            k: (cg / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.peak",
                "memory.swap.peak",
                "memory.swap.max",
            )
        },
    )
    (OUT / "census.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps({s: r["families"] for s, r in strata.items()}),
        stats["enrollment_gate"],
    )


if __name__ == "__main__":
    main()
