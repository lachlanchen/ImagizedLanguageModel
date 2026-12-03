"""Audit enhanced nominal subjects on the frozen optical event sample (CPU only).

Run python -m scripts.etym.audit_controlled_subjects, then rerun with --join.
training_heads() streams the authenticated training overlay in samples("train") order.
All *index fields address the primary raster page, including punctuation, from zero.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import gzip
from hashlib import sha256
from itertools import groupby
import json
import os
from pathlib import Path
import re
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic

from scripts.etym import prepare_event_arguments as primary
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha

ROOT = primary.ROOT
OUT = ROOT / "references/evidence/controlled_event_subjects"
PROTOCOL = ROOT / "references/controlled_event_subjects_protocol.md"
PROTOCOL_HASH = "7557875614e57c13f36258490744ecb79e968870ec577b72c34ee101288849e2"
PREP = primary.PUBLIC / "preparation.json"
PREP_HASH = "e41255009c404ca48894e2900def8caffd97d89cac17c570f4fb82e1392013fc"
OVERLAY = "training_heads.jsonl.gz"
ARMS = ("geometry", "ink")
CHOICES = ("absence", "enhanced", "other")


def inputs():
    require(
        sha(PROTOCOL) == PROTOCOL_HASH and sha(PREP) == PREP_HASH,
        "Changed registration or accepted preparation",
    )
    receipt = read(PREP)
    manifest = (
        primary.sources()
    )  # Authenticates all five raw files, in preparation order.
    require(manifest == receipt["sources"], "Raw sources differ from preparation")
    require(
        sha(Path(primary.__file__)) == receipt["code_sha256"],
        "Changed preparation code",
    )
    require(
        sha(primary.PUBLIC / primary.LOCATORS) == receipt["locators_sha256"],
        "Changed primary locators",
    )
    for split, expected in receipt["archives_sha256"].items():
        require(
            sha(primary.DATA / f"{split}.zip") == expected, f"Changed {split} archive"
        )
    return receipt, manifest


def accepted_pages(receipt, manifest, *, held_only=False):
    """Read the original byte slices, verifying raw, page and predicate identities."""
    with gzip.open(primary.PUBLIC / primary.LOCATORS) as locators:
        for name, info in manifest.items():
            split = info["split"]
            with (primary.RAW / name).open("rb") as source:
                for _ in range(receipt["by_source"][name]["sentences"]["kept"]):
                    loc = json.loads(next(locators))
                    require(loc["file"] == name, "Misordered primary locator")
                    if held_only and split == "train":
                        continue
                    source.seek(loc["offset"])
                    blob = source.read(loc["length"])
                    require(
                        len(blob) == loc["length"]
                        and sha256(blob).hexdigest() == loc["sha256"],
                        "Raw block hash mismatch",
                    )
                    (sid,) = [
                        s[12:].decode()
                        for s in blob.splitlines()
                        if s.startswith(b"# sent_id = ")
                    ]
                    require(
                        loc["source"] == f"{info['corpus']}/{split}/{sid}",
                        "Raw sentence ID mismatch",
                    )
                    yield split, loc, blob
        require(next(locators, None) is None, "Surplus primary locators")


def subject_edges(fields):
    """Group integer surface dependents by the exact integer governor in DEPS."""
    edges = defaultdict(set)
    for word_id, *_, deps, _misc in fields:
        for entry in deps.split("|"):
            governor, _, relation = entry.partition(":")
            if governor.isdigit() and relation.split(":")[0] == "nsubj":
                edges[int(governor)].add((int(word_id), relation))
    return edges


def classify(edges, predicate_id, passive, availability):
    other = [(word, rel) for word, rel in edges if word != predicate_id]
    heads = {word for word, _ in other}
    flags = dict(
        self_edge=any(word == predicate_id for word, _ in edges),
        multiple_candidate_heads=len(heads) > 1,
        voice_conflict=any(
            ("pass" in rel.split(":")[1:]) != passive for _, rel in other
        ),
    )
    if availability == "unavailable":
        status = "unavailable"
    elif not other:
        status = "self_only" if flags["self_edge"] else "no_edge"
    elif flags["voice_conflict"]:
        status = "voice_conflict"
    elif flags["multiple_candidate_heads"]:
        status = "multiple"
    else:
        status = "unique"
    return status, flags, sorted(other)


def overlay_row(loc, pred, head, relations, passive, incoming):
    return dict(
        case_id=f"{loc['source']}#{pred + 1}",
        source=loc["source"],
        file=loc["file"],
        offset=loc["offset"],
        length=loc["length"],
        block_sha256=loc["sha256"],
        ink_sha256=loc["ink_sha256"],
        words=loc["words"],
        predicate_index=pred,
        predicate_id=pred + 1,
        head_index=head,
        head_id=head + 1,
        role="undergoer" if passive else "actor",
        predicate_relation=incoming,
        enhanced_relations=sorted(relations),
    )


def census(receipt, manifest, overlay):
    stats = {}
    held_hash = sha256()
    for split, pages in groupby(
        accepted_pages(receipt, manifest), key=lambda page: page[0]
    ):
        with closing(primary.samples(split)) as stream:
            for _, loc, blob in pages:
                fields = [
                    f
                    for row in blob.decode().splitlines()
                    if (f := row.split("\t"))[0].isdigit()
                ]
                n = len(fields)
                require(
                    [int(f[0]) for f in fields] == list(range(1, loc["words"] + 1)),
                    "Word ID mismatch",
                )
                edges = subject_edges(fields)
                annotated = sum(f[8] != "_" for f in fields)
                availability = (
                    "complete"
                    if annotated == n
                    else "partial"
                    if annotated
                    else "unavailable"
                )
                counts = stats.setdefault(
                    loc["file"],
                    dict(
                        pages=0,
                        predicates=0,
                        absent_subjects=0,
                        by_role=Counter(),
                        availability=Counter(),
                        outcomes=Counter(
                            dict.fromkeys(
                                (
                                    "unique",
                                    "multiple",
                                    "voice_conflict",
                                    "no_edge",
                                    "self_only",
                                    "unavailable",
                                ),
                                0,
                            )
                        ),
                        flags=Counter(),
                        absent_by_incoming=Counter(),
                        unique_by_incoming=Counter(),
                        edges_by_incoming_and_relation=defaultdict(Counter),
                        unique_relations=Counter(),
                    ),
                )
                counts["pages"] += 1
                for pred in loc["predicates"]:
                    case, words, p, actor, undergoer, passive, _ = next(stream)
                    require(
                        case == f"{loc['source']}#{pred + 1}"
                        and p == pred
                        and len(words) == n,
                        "Prepared sample and raw predicate differ",
                    )
                    counts["predicates"] += 1
                    if (undergoer if passive else actor) != n:
                        continue
                    incoming = fields[p][7]
                    counts["absent_subjects"] += 1
                    counts["absent_by_incoming"][incoming] += 1
                    counts["availability"][availability] += 1
                    status, flags, other = classify(
                        edges[p + 1], p + 1, passive, availability
                    )
                    counts["flags"].update(flags)
                    counts["outcomes"][status] += 1
                    for _, rel in edges[p + 1]:
                        counts["edges_by_incoming_and_relation"][incoming][rel] += 1
                    if status == "unique":
                        row = overlay_row(
                            loc,
                            p,
                            other[0][0] - 1,
                            [r for _, r in other],
                            passive,
                            incoming,
                        )
                        counts["unique_by_incoming"][incoming] += 1
                        counts["unique_relations"].update(row["enhanced_relations"])
                        counts["by_role"][row["role"]] += 1
                        if split == "train":
                            overlay.write(line(row))
                        else:
                            held_hash.update(line(row))
            require(next(stream, None) is None, "Surplus prepared predicate")
    return stats, held_hash.hexdigest()


def raw_heads(blob):
    """Second extractor: test the literal governor prefix separately for each missing subject."""
    fields = [
        row.decode().split("\t")
        for row in blob.splitlines()
        if re.match(rb"^[0-9]+\t", row)
    ]
    cases, _ = primary.arguments(fields)
    for pred, a, u, passive, inherited in cases:
        n = len(fields)
        head, relations = None, []
        if (u if passive else a) == n:
            prefix = f"{pred + 1}:"
            found = set()
            incompatible = False
            for word0, f in enumerate(fields):
                if word0 == pred:
                    continue
                for dep in f[8].split("|"):
                    if not dep.startswith(prefix):
                        continue
                    rel = dep[len(prefix) :]
                    if rel != "nsubj" and not rel.startswith("nsubj:"):
                        continue
                    if (":pass:" in f":{rel}:") != passive:
                        incompatible = True
                    found.add(word0)
                    relations.append(rel)
            if len(found) == 1 and not incompatible:
                (head,) = found
        yield (
            pred,
            a,
            u,
            passive,
            inherited,
            head,
            sorted(set(relations)),
            fields[pred][7],
        )


def validate_row(row, loc, pred, head, relations, passive, incoming):
    # Check the serialized address, both index conventions, actual relation and raw block.
    expected_case = loc["source"] + "#" + str(pred + 1)
    require(
        row["source"] == loc["source"]
        and row["case_id"] == expected_case
        and row["file"] == loc["file"]
        and row["offset"] == loc["offset"]
        and row["length"] == loc["length"]
        and row["block_sha256"] == loc["sha256"]
        and row["ink_sha256"] == loc["ink_sha256"]
        and row["words"] == loc["words"]
        and row["predicate_id"] == pred + 1
        and row["predicate_index"] == pred
        and row["head_id"] == head + 1
        and row["head_index"] == head
        and row["role"] == ("undergoer" if passive else "actor")
        and row["predicate_relation"] == incoming
        and row["enhanced_relations"] == relations,
        f"Independent raw recount differs at {expected_case}",
    )


def recount(receipt, manifest, rows):
    counts = Counter()
    held_hash = sha256()
    for split, loc, blob in accepted_pages(receipt, manifest):
        checked = []
        for pred, _, _, passive, _, head, rels, incoming in raw_heads(blob):
            checked.append(pred)
            if head is None:
                continue
            counts[loc["file"]] += 1
            if split == "train":
                row = next(rows, None)
                require(row is not None, "Missing serialized training head")
                validate_row(row, loc, pred, head, rels, passive, incoming)
            else:
                held_hash.update(
                    line(overlay_row(loc, pred, head, rels, passive, incoming))
                )
        require(checked == loc["predicates"], "Raw basic predicate set differs")
    require(next(rows, None) is None, "Surplus serialized training head")
    return counts, held_hash.hexdigest()


def training_heads():
    """Yield public training records, authenticated before the first row is returned."""
    meta = read(OUT / "coverage.json")
    require(
        meta["preparation_sha256"] == PREP_HASH
        and meta["protocol_sha256"] == PROTOCOL_HASH
        and sha(OUT / OVERLAY) == meta["overlay_sha256"],
        "Overlay binding differs",
    )
    with gzip.open(OUT / OVERLAY) as stream:
        for row in map(json.loads, stream):
            require(
                row["source"].split("/", 2)[1] == "train", "Non-training overlay row"
            )
            yield row


def limits():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    memory = 2 * 1024**3
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min([memory] + [v for v in (soft, hard) if v >= 0])
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    signal.alarm(600)


def usage(start):
    return dict(
        cpu_cores=len(os.sched_getaffinity(0)),
        seconds=monotonic() - start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
    )


def audit(start):
    require(not OUT.exists(), f"Coverage already published at {OUT}")
    receipt, manifest = inputs()
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        dest = Path(tmp) / OUT.name
        dest.mkdir()
        with packed(dest / OVERLAY) as stream:
            stats, held_hash = census(receipt, manifest, stream)
        with gzip.open(dest / OVERLAY) as f:
            counts, independent_hash = recount(receipt, manifest, map(json.loads, f))
        require(held_hash == independent_hash, "Held head recount differs")
        for name, group in stats.items():
            require(
                group["outcomes"]["unique"] == counts[name]
                and group["predicates"]
                == receipt["by_source"][name]["predicates"]["kept"],
                "Census denominator or raw head count differs",
            )
        train = sum(counts[k] for k in manifest if manifest[k]["split"] == "train")
        held = sum(counts.values()) - train
        save(
            dest / "coverage.json",
            dict(
                protocol_sha256=PROTOCOL_HASH,
                preparation_sha256=PREP_HASH,
                audit_code_sha256=sha(Path(__file__)),
                locators_sha256=receipt["locators_sha256"],
                sources=manifest,
                archives_sha256=receipt["archives_sha256"],
                by_file=stats,
                independent_raw_unique_by_file={k: counts[k] for k in manifest},
                training_unique=train,
                held_unique=held,
                qualifies_comparison=train >= 500 and held >= 50,
                held_rows_sha256=held_hash,
                overlay=OVERLAY,
                overlay_sha256=sha(dest / OVERLAY),
                resources=usage(start),
            ),
        )
        dest.rename(OUT)
    print(
        f"{train} training heads, {held} held heads. Overlay: {OUT / OVERLAY}",
        flush=True,
    )


def ledger_predictions(row, split, case, pred, n, passive, inherited, a, u):
    require(
        (
            row["split"],
            row["source"],
            row["verb"],
            row["n"],
            row["passive"],
            row["inherited"],
        )
        == (split, case, pred, n, passive, inherited),
        f"Ledger case differs at {case}",
    )
    require(
        [r["gold"] for r in row["roles"]] == [a, u], f"Primary labels differ at {case}"
    )
    predictions = [r["pred"] for r in row["roles"]]
    require(
        all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= n
            for v in predictions
        ),
        "Prediction outside page",
    )
    return predictions[int(passive)]


def panels():
    return dict(
        n=0,
        by_arm={arm: dict.fromkeys(CHOICES, 0) for arm in ARMS},
        geometry_by_ink={choice: dict.fromkeys(CHOICES, 0) for choice in CHOICES},
    )


def increment(panel, choices):
    panel["n"] += 1
    for arm, choice in zip(ARMS, choices, strict=True):
        panel["by_arm"][arm][choice] += 1
    panel["geometry_by_ink"][choices[0]][choices[1]] += 1


def join(start):
    output = OUT / "held_readers.json"
    require(not output.exists(), f"Already published at {output}")
    receipt, manifest = inputs()
    coverage = read(OUT / "coverage.json")
    require(
        coverage["audit_code_sha256"] == sha(Path(__file__))
        and sum(1 for _ in training_heads()) == coverage["training_unique"],
        "Coverage binding differs",
    )
    result_path = primary.PUBLIC / "result.json"
    result_hash = sha(result_path)
    require(
        result_hash
        == "656bcc02444e80f650c106a25e022311a5111631a04db5362d0bb80c0f9ed230",
        "Changed frozen primary result",
    )
    result = read(result_path)
    streams, bindings = {}, {}
    held_seen, held_hash = Counter(), sha256()
    groups = {s: panels() for s in ("all", "actor", "undergoer", "EWT", "GUM", "PUD")}
    with ExitStack() as stack:
        for arm in ARMS:
            path = primary.PUBLIC / f"{arm}.json"
            require(sha(path) == result["arms"][arm], f"Changed frozen {arm} receipt")
            arm_meta = read(path)
            require(
                arm_meta["arm"] == arm
                and arm_meta["input_hashes"][str(PREP.relative_to(ROOT))] == PREP_HASH,
                f"Unmatched {arm} preparation",
            )
            ledger = primary.PUBLIC / f"{arm}_events.jsonl.gz"
            bindings[arm] = sha(ledger)
            require(
                bindings[arm] == arm_meta["files"][ledger.name], f"Changed {arm} ledger"
            )
            streams[arm] = map(json.loads, stack.enter_context(gzip.open(ledger)))
        for split, loc, blob in accepted_pages(receipt, manifest, held_only=True):
            for p, a, u, passive, inherited, head, rels, incoming in raw_heads(blob):
                n = loc["words"]
                case = f"{loc['source']}#{p + 1}"
                predictions = [
                    ledger_predictions(
                        next(streams[arm]), split, case, p, n, passive, inherited, a, u
                    )
                    for arm in ARMS
                ]
                held_seen[split] += 1
                if head is None:
                    continue
                row = overlay_row(loc, p, head, rels, passive, incoming)
                held_hash.update(line(row))
                choices = [
                    "absence" if i == n else "enhanced" if i == head else "other"
                    for i in predictions
                ]
                for key in ("all", split, row["role"]):
                    increment(groups[key], choices)
        require(
            all(next(stream, None) is None for stream in streams.values()),
            "Surplus ledger rows",
        )
    require(
        held_hash.hexdigest() == coverage["held_rows_sha256"]
        and groups["all"]["n"] == coverage["held_unique"],
        "Conflict set differs from coverage",
    )
    for name, info in manifest.items():
        if info["split"] != "train":
            require(
                held_seen[info["split"]]
                == receipt["by_source"][name]["predicates"]["kept"],
                "Held denominator mismatch",
            )
    resources = usage(start)
    require(
        resources["seconds"] + coverage["resources"]["seconds"] < 600,
        "Audit time exceeded",
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp) / output.name
        save(
            stage,
            dict(
                primary_result_sha256=result_hash,
                arm_receipts_sha256=result["arms"],
                ledgers_sha256=bindings,
                coverage_sha256=sha(OUT / "coverage.json"),
                overlay_sha256=coverage["overlay_sha256"],
                held_rows_sha256=held_hash.hexdigest(),
                verified_primary_rows_per_arm=held_seen,
                counts=groups,
                resources=resources,
            ),
        )
        stage.rename(output)
    print(json.dumps(groups["all"]["by_arm"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--join", action="store_true", help="recount frozen held predictions"
    )
    args = parser.parse_args()
    start = monotonic()
    limits()
    if args.join:
        join(start)
    else:
        audit(start)


if __name__ == "__main__":
    main()
