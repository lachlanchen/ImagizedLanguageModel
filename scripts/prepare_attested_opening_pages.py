"""Freeze the natural and hypothetical source pages for the attested-opening study.

Run python -m scripts.prepare_attested_opening_pages. The only model-study
artifact read from the previous evaluations is source-side selection evidence.
The public receipt is written last; subsequent invocations verify the seal.
"""

import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

from collections import Counter
import fcntl
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import evaluate_visual_boundary_origins as prior
from scripts.evaluate_visual_clause_split import check, file_hash, load, write_json
from scripts.natural_reason_data import QUESTION, ROOT, page

PROTOCOL = ROOT / "references/attested_clause_openings_protocol.md"
OLD48 = prior.PUBLIC / "sources.json"
OLD16 = ROOT / "references/evidence/grounded_ink_eval/inputs.json"
LAST_PAGES = ROOT / "artifacts/grounded_ink_eval/inputs/pages.json"
ANNOTATED = prior.DATA / "origin_sentences/pages.json"
WIKI_ANNOTATED = prior.WORK / "training_pairs.json"
INPUTS = ROOT / "artifacts/attested_openings/inputs"
RECEIPT = ROOT / "references/evidence/attested_openings/inputs.json"
PREFIX = "attested-optical-opening-1|"
PINS = {
    PROTOCOL: "bfeb3f52c336ce35a71cf6c3bac9ac88a70b361486c327634441b428fd20a946",
    prior.SHARD: "86aa4cfe5b478a2025b958a9c8b7de19dacf43da32ac25e5e716e11349dbbb9e",
    prior.LOCATORS: "a2358749b9456e7917a1d052c9749cd28a3eebbfa479e2188b9139700b6bd350",
    OLD48: "a42f70a77f5338476d3c9a9b175b14261bbbfd04e3c72a6043665daa0ca2e965",
    OLD16: "5f138e613c7e3434aeb0f92161a9bd7d9aa2cd7a36c9ec24df8723dc384fc70e",
    ANNOTATED: "e8d862ae908ffc4f6bba8e73cf31d300bf719821dcb98b06d1440aefcfbfda88",
    WIKI_ANNOTATED: "67768033ef033d320865a4cb0c817ecc7e0d0cbbf0d398a8deacf272d9932ebf",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm_sha(text):
    return prior.text_sha(prior.norm(text))


def exclusions():
    for path, expected in PINS.items():
        check(path, expected)
    with prior.LOCATORS.open() as stream:
        locs = [(norm_sha(r["head"]), r["source_sha"]) for r in map(json.loads, stream)]
    require(len(locs) == 826, "Prior reason locator count differs")
    old48 = load(OLD48)["source_roster"]
    old16_receipt = load(OLD16)
    check(LAST_PAGES, old16_receipt["files"]["inputs/pages.json"])
    old16 = [r for r in load(LAST_PAGES) if r["version"] == "natural"]
    changed8 = [r for r in load(LAST_PAGES) if r["version"] == "hypothetical"]
    require(
        (len(old48), len(old16), len(changed8)) == (48, 16, 8),
        "Prior transfer roster differs",
    )
    old_heads = {r["normalized_head_sha256"] for r in old48} | {
        norm_sha(r["head"]) for r in old16
    }
    old_sources = {r["normalized_source_sha256"] for r in old48} | {
        norm_sha(r["source"]) for r in old16
    }
    require(
        len(old_heads) == len(old_sources) == 64,
        "Previous natural sources are not distinct",
    )
    annotated = load(ANNOTATED)
    wiki = load(WIKI_ANNOTATED)
    require((len(annotated), len(wiki)) == (48, 24), "Annotated source counts differ")
    sets = dict(
        reason_head={h for h, _ in locs},
        reason_paragraph=set(),
        transfer_head=old_heads,
        transfer_paragraph=old_sources,
        annotated_head={norm_sha(r["head"]) for r in annotated},
        annotated_paragraph={norm_sha(r["source"]) for r in annotated},
        previous_hypothetical_paragraph={norm_sha(r["source"]) for r in changed8},
        reviewed_wikisplit_source={norm_sha(r["source"]) for r in wiki},
    )
    return sets, {s for _, s in locs}


def select():
    excluded, old_raw = exclusions()
    resolved = set()
    buckets = Counter()
    reasons = Counter()
    eligible_overlap = Counter(dict.fromkeys(excluded, 0))
    candidates = []
    rows = 0
    with gzip.open(prior.SHARD, "rt", encoding="utf-8") as stream:
        for idx, r in enumerate(map(json.loads, stream)):
            rows += 1
            head, source = r["word"], r["text"]
            raw = prior.text_sha(source)
            if raw in old_raw:
                resolved.add(raw)
                excluded["reason_paragraph"].add(norm_sha(source))
            hn = prior.norm(head)
            family = prior.text_sha(hn)
            bucket = int(family, 16) % 5
            buckets[bucket] += 1
            if bucket != 4:
                reasons["training_bucket"] += 1
            elif not 15 <= len(source.split()) <= 80:
                reasons["source_length"] += 1
            elif not prior.MARK.search(" ".join(source.split())):
                reasons["no_registered_reason_cue"] += 1
            else:
                sn = prior.norm(source)
                order = prior.text_sha(PREFIX + sn + "\n" + hn)
                candidates.append(
                    (
                        order,
                        idx,
                        dict(
                            head=head,
                            source=source,
                            sense=r.get("etymology_number"),
                            bucket=bucket,
                            family=family,
                            release_row=idx,
                            order_sha256=order,
                            normalized_source_sha256=prior.text_sha(sn),
                            source_sha256=raw,
                        ),
                    )
                )
    require(
        rows == 384181 and resolved == old_raw,
        "Shard or prior paragraph recovery incomplete",
    )
    heads, paras, eligible = set(), set(), []
    for order, idx, r in sorted(candidates, key=lambda item: item[:2]):
        h, s = r["family"], r["normalized_source_sha256"]
        matches = [
            k for k, v in excluded.items() if (h if k.endswith("_head") else s) in v
        ]
        eligible_overlap.update(matches)
        if matches:
            reasons[matches[0]] += 1
        elif not prior.norm(r["head"]) or not all(
            prior.visible(ch) for ch in set(r["head"] + r["source"]) if not ch.isspace()
        ):
            reasons["unrenderable"] += 1
        elif h in heads:
            reasons["duplicate_head"] += 1
        elif s in paras:
            reasons["duplicate_paragraph"] += 1
        else:
            heads.add(h)
            paras.add(s)
            eligible.append(r)
    require(
        len(eligible) >= 16 and sum(reasons.values()) + len(eligible) == rows,
        "Exclusion tally mismatch",
    )
    classifications = {
        k: reasons[k]
        for k in [
            "training_bucket",
            "source_length",
            "no_registered_reason_cue",
            *excluded,
            "unrenderable",
            "duplicate_head",
            "duplicate_paragraph",
        ]
    }
    return eligible[:16], dict(
        shard_rows=rows,
        bucket_counts=dict(sorted(buckets.items())),
        cue_and_length_in_bucket_4=len(candidates),
        prior_reason_records=826,
        resolved_prior_distinct_raw_sources=len(resolved),
        previous_distinct_heads=64,
        annotated_dictionary_source_pages=48,
        classification_in_priority_order=classifications,
        population_sizes={k: len(v) for k, v in excluded.items()},
        overlap_before_priority=eligible_overlap,
        eligible_distinct=len(eligible),
        eligible_after_first_16=len(eligible) - 16,
    )


# The keys bind each judgment to the original, unnormalized source bytes.
EDITS = {
    "7575684f27b41c2785952d9b8588f9591e25f46011763f930427dc00e6b2711a": (
        "the Narrows of Lake Manitoba",
        "the channel between two islands in Lake Winnipeg",
        "The entry connects the name Manitoba with the Narrows of Lake Manitoba.",
        "The entry connects the name Manitoba with the channel between two islands in Lake Winnipeg.",
    ),
    "5d23d18313eff3b707998d733de3f97d12e379fcb15788d473a66c3bf5245378": (
        "James Curtis Hepburn",
        "William Henry Hepburn",
        "The romanization system takes its name from its inventor, James Curtis Hepburn.",
        "The romanization system takes its name from its inventor, William Henry Hepburn.",
    ),
    "f9bdfbb9b75830e4f50fb4115e742bcac8a79627d419a885079b3ac54b4431a9": (
        "the island on which it is located",
        "the harbour beside it",
        "The town of Twillingate takes its name from the island on which it stands.",
        "The town of Twillingate takes its name from the harbour beside it.",
    ),
    "b8550ecd75bc85c3d3a5e5398b2b2636b6ea4f7123eddfd7507713243c06c322": (
        "is named for the lordship",
        "is thought to be named for the lordship",
        "The entry states that the French Bourbon dynasty was named for the lordship of Bourbon l'Archambault.",
        "The entry presents the lordship of Bourbon l'Archambault as the probable namesake of the French Bourbon dynasty.",
    ),
    "bbae2566a0e50b04e59f0f43ac6581a891376d55c5f3eca52486b9d319666ae4": (
        "whipping the cream allowed it to stay fresh for several days",
        "the whipped cream kept its shape for several days",
        "Everlasting refers to the cream staying fresh for several days after whipping.",
        "Everlasting refers to the whipped cream holding its shape for several days.",
    ),
    "ce052df30585b151a71daa0d2bee1bbf035ca45890bf6fe6246735d70941c7a5": (
        "the Lantau Peak on the island",
        "a split rock at the island’s eastern tip",
        "The Cantonese name meaning “broken head” refers to Lantau Peak on the island.",
        "The Cantonese name meaning “broken head” refers to a split rock at the island’s eastern tip.",
    ),
    "607fed75ca3f8df894aabacfca2e7f28a0ba3836bcd90415bd8b5b3b1e2bf02d": (
        "the city in Pennsylvania",
        "the city of Chester in England",
        "The village of Chester in Nova Scotia was likely named for the city in Pennsylvania.",
        "The village of Chester in Nova Scotia was likely named for the English city of Chester.",
    ),
    "99f326bd60d33df3fbceec44932069e80e9520d68ad30e12a980f0c6a67e0805": (
        "the Jura Mountains of Switzerland",
        "the Jura Mountains of France",
        "The name refers to the discovery and type location in the Swiss Jura Mountains.",
        "The name refers to the discovery and type location in the French Jura Mountains.",
    ),
}


def verify(directory, receipt):
    for name, digest in receipt["files"].items():
        check(directory / name, digest)
    rows = load(directory / "pages.json")
    require(
        [r["version"] for r in rows] == ["natural"] * 16 + ["changed"] * 8,
        "Unexpected panel order",
    )
    for key in ("case", "path", "sha256", "normalized_source_sha256"):
        require(len({r[key] for r in rows}) == 24, f"Duplicate {key}")
    families = [r["family"] for r in rows]
    require(
        len(set(families[:16])) == 16 and families[:8] == families[16:],
        "Family mismatch",
    )
    require(
        {r["path"] for r in rows} | {"question.png", "pages.json"}
        == receipt["files"].keys(),
        "Manifest coverage",
    )
    for i, r in enumerate(rows):
        require(
            norm_sha(r["head"]) == r["family"] and int(r["family"], 16) % 5 == 4,
            "Wrong bucket",
        )
        require(
            prior.text_sha(r["source"]) == r["source_sha256"]
            and norm_sha(r["source"]) == r["normalized_source_sha256"],
            "Source digest",
        )
        require(
            bool(r["expected_fact"]) == (i < 8 or i >= 16), "Expected fact coverage"
        )
        require(receipt["files"][r["path"]] == r["sha256"], "PNG identity")
        prior.check_page((directory / r["path"]).read_bytes(), r)
        if i < 8:
            old, new, f0, f1 = EDITS[r["source_sha256"]]
            other = rows[i + 16]
            require(
                r["source"].count(old) == 1
                and new not in r["source"]
                and r["source"].replace(old, new, 1) == other["source"]
                and (r["expected_fact"], other["expected_fact"]) == (f0, f1),
                "Paired change differs",
            )
    question = (directory / "question.png").read_bytes()
    require(
        prior.digest(question) == load(OLD48)["question_sha256"]
        and [w for line in prior.read_runs(prior.raster(question)) for w in line]
        == prior.tokens(QUESTION),
        "Question readback",
    )


def prepare(stage):
    natural, counts = select()
    require(
        [r["source_sha256"] for r in natural[:8]] == list(EDITS),
        "First eight sources differ",
    )
    rows, changed, edits = [], [], []
    for i, record in enumerate(natural):
        row = dict(
            record,
            index=i,
            case=f"{i:02d}-natural",
            version="natural",
            expected_fact=None,
        )
        rows.append(row)
        if i < 8:
            old, new, original_fact, changed_fact = EDITS[row["source_sha256"]]
            require(
                row["source"].count(old) == 1 and new not in row["source"],
                "Invalid edit",
            )
            source = row["source"].replace(old, new, 1)
            row["expected_fact"] = original_fact
            other = dict(
                row,
                source=source,
                case=f"{i:02d}-changed",
                version="changed",
                expected_fact=changed_fact,
                source_sha256=prior.text_sha(source),
                normalized_source_sha256=norm_sha(source),
            )
            changed.append(other)
            edits.append(
                dict(
                    family=row["family"],
                    head=row["head"],
                    old=old,
                    new=new,
                    offset=row["source"].index(old),
                    natural_expected_fact=original_fact,
                    hypothetical_expected_fact=changed_fact,
                )
            )
    rows.extend(changed)
    for row in rows:
        require(
            all(prior.visible(c) for c in set(row["source"]) if not c.isspace()),
            "Incomplete glyph coverage",
        )
        blob = prior.as_png(page(row))
        row["path"] = row["case"] + ".png"
        row["sha256"] = prior.digest(blob)
        (stage / row["path"]).write_bytes(blob)
    (stage / "question.png").write_bytes(
        prior.as_png(prior.picture(prior.tokens(QUESTION)))
    )
    write_json(stage / "pages.json", rows)
    files = {p.name: file_hash(p) for p in sorted(stage.iterdir())}
    receipt = dict(
        protocol_sha256=PINS[PROTOCOL],
        script_sha256=file_hash(Path(__file__)),
        release=load(OLD48)["release"],
        pins={str(p.relative_to(ROOT)): s for p, s in PINS.items()},
        counts=dict(counts, natural=16, changed=8, pairs=8),
        cues=prior.CUES,
        normalization="NFKC, casefold, collapse whitespace with single ASCII spaces and trim",
        order="SHA256(UTF-8('attested-optical-opening-1|' + normalized paragraph + LF + normalized head)); zero-based release row breaks ties",
        bucket="Unsigned big-endian SHA256 of UTF-8 normalized head modulo 5; held bucket 4",
        inputs_directory=str(INPUTS.relative_to(ROOT)),
        question=QUESTION,
        question_sha256=files["question.png"],
        pages_sha256=files["pages.json"],
        files=files,
        interventions=edits,
        ineligible_interventions=[],
        intervention_scope="First eight natural families; remaining eight scheduled only for natural evaluation.",
        held_normalized_paragraph_sha256=[r["normalized_source_sha256"] for r in rows],
        cases=[
            {
                k: r[k]
                for k in (
                    "index",
                    "case",
                    "version",
                    "head",
                    "release_row",
                    "family",
                    "order_sha256",
                    "normalized_source_sha256",
                    "path",
                    "sha256",
                )
            }
            for r in rows
        ],
    )
    verify(stage, receipt)
    return receipt


def main():
    INPUTS.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(INPUTS, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if RECEIPT.exists():
            receipt = load(RECEIPT)
            check(Path(__file__), receipt["script_sha256"])
            verify(INPUTS, receipt)
        else:
            with TemporaryDirectory(dir=INPUTS) as tmp:
                stage = Path(tmp)
                receipt = prepare(stage)
                for name in receipt["files"]:
                    (stage / name).replace(INPUTS / name)
                verify(INPUTS, receipt)
                write_json(stage / "receipt.json", receipt)
                (stage / "receipt.json").replace(RECEIPT)
        print(
            f"Sealed 16 natural pages, 8 hypothetical pages and one question. Receipt {file_hash(RECEIPT)}"
        )
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
