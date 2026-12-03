"""Score frozen standalone-sentence PNGs. Run with python -m scripts.score_standalone_sentence."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations, islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/standalone_sentence"
PUBLIC = ROOT / "references/evidence/standalone_sentence"
MODEL = ROOT / "models/standalone_sentence/editor.joblib"
PROTOCOL = ROOT / "references/pictured_standalone_sentence_protocol.md"
ARMS = ("trained", "identity", "exchanged")
FIELDS = ("title", "section", "before", "sentence", "after")
CELL = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def file_digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sequence_digest(words):
    return digest("\n".join(words).encode("ascii"))


def decode_png(blob, page=False):
    """Read complete word surfaces without the editor's packing or decoding code."""
    regions = [[]]
    rows = 0
    with Image.open(BytesIO(blob)) as im:
        require(im.format == "PNG" and im.mode == "L", "Expected a grayscale PNG")
        require(im.width % CELL == im.height % CELL == 0, "Misaligned image")
        for y in range(0, im.height, CELL):
            strip = im.crop((0, y, im.width, y + CELL))
            if page and strip.getextrema() == (127, 127):
                require(rows > 0, "Missing page region")
                regions.append([])
                rows = 0
                continue
            rows += 1
            ink = ImageOps.invert(strip)
            word = bytearray()
            for x in range(0, im.width, CELL):
                tile = ink.crop((x, 0, x + CELL, CELL))
                if tile.getbbox() is not None:
                    word.extend(tile.tobytes())
                elif word:
                    regions[-1].append(digest(word))
                    word.clear()
            if word:
                regions[-1].append(digest(word))
    require(rows > 0 and len(regions) == (5 if page else 1), "Wrong region count")
    return regions if page else regions[0]


def text_keys(text):
    from scripts.natural_reason_data import runs

    return [digest(word) for word in runs(text)]


def input_fields(source):
    start, end = source["span"]
    paragraph = source["paragraph"]
    require(paragraph[start:end] == source["sentence"], "Invalid source span")
    return [
        source["title"],
        " ".join(source["sections"]),
        paragraph[:start],
        source["sentence"],
        paragraph[end:],
    ]


def verify_pixels(cases, sources, archive):
    ids = [c["id"] for c in cases]
    require(
        ids == [s["id"] for s in sources] and len(set(ids)) == len(ids),
        "Incorrect development roster or order",
    )
    members = set()

    def read(name, expected_hash, path):
        require(name == path and path not in members, f"Wrong or reused image: {name}")
        members.add(path)
        blob = archive.read(name)
        require(digest(blob) == expected_hash, f"Image hash mismatch: {name}")
        return blob

    for i, (case, source) in enumerate(zip(cases, sources, strict=True)):
        ident = case["id"]
        if case["status"] != "ok":
            require(
                case["status"] == "unrenderable"
                and case.get("reason")
                and not case.get("arms"),
                f"Unexplained missing emissions: {ident}",
            )
            continue
        blob = read(case["source"], case["source_sha256"], f"{i:03d}/source.png")
        regions = decode_png(blob, page=True)
        for field, observed, original in zip(
            FIELDS, regions, input_fields(source), strict=True
        ):
            require(observed == text_keys(original), f"Wrong {field} pixels: {ident}")
        require(bool(regions[3]), f"Empty selected sentence: {ident}")
        require(set(case["arms"]) == set(ARMS), f"Missing arm: {ident}")
        reachable = case["reachable"]
        require(
            len(reachable) == len(set(reachable))
            and all(re.fullmatch(r"[0-9a-f]{64}", key) for key in reachable),
            f"Invalid candidate digests: {ident}",
        )
        for arm in ARMS:
            output = case["arms"][arm]
            data = read(output["image"], output["sha256"], f"{i:03d}/{arm}.png")
            actual = decode_png(data)
            require(
                actual == output["sequence"] and actual, f"Wrong {arm} ink: {ident}"
            )
            if arm == "identity":
                require(actual == regions[3], f"Identity changed the sentence: {ident}")
            if arm in ("trained", "identity"):
                require(
                    sequence_digest(actual) in reachable,
                    f"Missing {arm} candidate: {ident}",
                )
        donor = next(
            (
                j
                for step in range(1, len(ids))
                if cases[j := (i + step) % len(ids)]["status"] == "ok"
                and sources[j]["article_url"] != source["article_url"]
            ),
            None,
        )
        require(
            donor is not None and case["donor_id"] == ids[donor],
            f"Wrong donor: {ident}",
        )
    require(
        len(archive.namelist()) == len(members) and set(archive.namelist()) == members,
        "Duplicate or unaccounted PNG archive members",
    )


def score_case(case, source, refs):
    require(case["id"] == source["id"] == refs["id"], "Source/reference ID mismatch")
    ok = case["status"] == "ok"
    arms = case.get("arms", {})
    outputs = {arm: tuple(value["sequence"]) for arm, value in arms.items()}
    reachable = set(case.get("reachable", []))
    targets = {}
    votes = []
    for index, annotation in enumerate(refs["annotations"]):
        category = annotation["category"]
        require(
            annotation["original_sentence"] == source["sentence"],
            f"Annotation sentence differs: {case['id']}",
        )
        vote = dict(index=index, category=category)
        if category == "IMPOSSIBLE":
            vote.update(target_index=None, reachable=None, exact=None)
        else:
            require(category in ("UNNECESSARY", "DONE"), f"Unknown vote: {category}")
            target = (
                annotation["decontextualized_sentence"]
                if category == "DONE"
                else annotation["original_sentence"]
            )
            require(isinstance(target, str) and target.strip(), "Empty feasible target")
            if target not in targets:
                record = dict(index=len(targets), text_sha256=digest(target.encode()))
                try:
                    keys = tuple(text_keys(target))
                    require(bool(keys), "No visible target words")
                except ValueError as exc:
                    record.update(
                        sequence_sha256=None,
                        error=str(exc),
                        reachable=None,
                        exact=None,
                        matches_original=None,
                    )
                else:
                    address = sequence_digest(keys)
                    try:
                        original = (
                            outputs["identity"]
                            if ok
                            else tuple(text_keys(source["sentence"]))
                        )
                    except ValueError:
                        original = None
                    record.update(
                        sequence_sha256=address,
                        words=len(keys),
                        matches_original=keys == original
                        if original is not None
                        else None,
                        reachable=address in reachable if ok else None,
                        exact={arm: keys == outputs.get(arm) for arm in ARMS},
                    )
                targets[target] = record
            rec = targets[target]
            vote.update(
                target_index=rec["index"],
                reachable=rec["reachable"],
                exact=rec["exact"],
            )
        votes.append(vote)
    require(
        list(targets) == refs["targets"] and votes, "Annotation/target bank mismatch"
    )
    records = list(targets.values())
    comparison = [r["matches_original"] for r in records]
    accepts = True if True in comparison else None if None in comparison else False
    exact = {arm: any(r["exact"] and r["exact"][arm] for r in records) for arm in ARMS}
    can_reach = any(r["reachable"] for r in records)
    if not ok:
        stage = "missing_output"
    elif not records:
        stage = "no_feasible_reference"
    elif exact["trained"]:
        stage = "trained_exact"
    elif can_reach:
        stage = "reachable_missed"
    elif any(r["sequence_sha256"] is None for r in records):
        stage = "reference_unrenderable"
    else:
        stage = "unreachable"
    return dict(
        id=case["id"],
        status=case["status"],
        reason=case.get("reason"),
        donor_id=case.get("donor_id"),
        source_sha256=case.get("source_sha256"),
        output_sha256={a: v["sha256"] for a, v in arms.items()},
        sequence_sha256={a: sequence_digest(seq) for a, seq in outputs.items()},
        candidate_count=len(reachable),
        candidate_set_sha256=sequence_digest(sorted(reachable)) if ok else None,
        annotations=votes,
        targets=records,
        feasible=bool(records),
        accepts_identity=accepts,
        all_feasible_change=bool(records) and accepts is False,
        exact=exact,
        reachable=can_reach,
        stage=stage,
    )


def summarize(rows):
    pairs = {}
    for a, b in combinations(ARMS, 2):
        counts = Counter((r["exact"][a], r["exact"][b]) for r in rows)
        pairs[f"{a}_vs_{b}"] = dict(
            both=counts[True, True],
            gain=counts[True, False],
            loss=counts[False, True],
            neither=counts[False, False],
            net=counts[True, False] - counts[False, True],
        )
    categories = Counter()
    vote_exact = Counter()
    for row in rows:
        for vote in row["annotations"]:
            categories[vote["category"]] += 1
            if vote["exact"]:
                vote_exact.update(a for a, hit in vote["exact"].items() if hit)
    stages = Counter(r["stage"] for r in rows)
    full = len(rows) == 256
    over_copy = pairs["trained_vs_identity"]
    gate = dict(
        full_panel=full,
        at_least_ten_gains=over_copy["gain"] >= 10,
        positive_net_over_copy=over_copy["net"] > 0,
        five_net_over_exchanged=pairs["trained_vs_exchanged"]["net"] >= 5,
    )
    return dict(
        panel=len(rows),
        rendered=sum(r["status"] == "ok" for r in rows),
        with_feasible_reference=sum(r["feasible"] for r in rows),
        with_unrenderable_reference=sum(
            any(t["sequence_sha256"] is None for t in r["targets"]) for r in rows
        ),
        votes_by_category=dict(categories),
        exact_votes={a: vote_exact[a] for a in ARMS},
        accepts_identity=sum(r["accepts_identity"] is True for r in rows),
        identity_acceptance_unknown=sum(r["accepts_identity"] is None for r in rows),
        all_feasible_change=sum(r["all_feasible_change"] for r in rows),
        exact={a: sum(r["exact"][a] for r in rows) for a in ARMS},
        exact_on_change_required={
            a: sum(r["all_feasible_change"] and r["exact"][a] for r in rows)
            for a in ARMS
        },
        outputs_differ_from_identity={
            a: sum(
                r["sequence_sha256"][a] != r["sequence_sha256"]["identity"]
                for r in rows
                if r["status"] == "ok"
            )
            for a in ARMS
        },
        reachable=sum(r["reachable"] for r in rows),
        reachable_on_change_required=sum(
            r["reachable"] and r["all_feasible_change"] for r in rows
        ),
        stages=dict(stages),
        stages_on_change_required=dict(
            Counter(r["stage"] for r in rows if r["all_feasible_change"])
        ),
        transitions=pairs,
        primary_editor_criteria=gate,
        meets_primary_editor_criteria=all(gate.values()),
    )


def make_specimens(path, rows, cases, refs, archive):
    from ilm.visual_lm.natural_reason import picture
    from scripts.natural_reason_data import runs

    examples = {}
    by_id = {c["id"]: c for c in cases}
    for label, winner, loser in (
        ("gain", "trained", "identity"),
        ("loss", "identity", "trained"),
    ):
        i = next(
            (
                i
                for i, r in enumerate(rows)
                if r["exact"][winner] and not r["exact"][loser]
            ),
            None,
        )
        if i is not None:
            examples[label] = i
    receipt = {}
    if not examples:
        return receipt
    with ZipFile(path, "w") as out:
        for label, i in examples.items():
            case = cases[i]
            files = {
                "source": archive.read(case["source"]),
                "donor_source": archive.read(by_id[case["donor_id"]]["source"]),
            }
            files.update({a: archive.read(case["arms"][a]["image"]) for a in ARMS})
            winner = "trained" if label == "gain" else "identity"
            target = next(
                t for t in rows[i]["targets"] if t["exact"] and t["exact"][winner]
            )
            gold = refs[i]["targets"][target["index"]]
            buf = BytesIO()
            picture(runs(gold)).save(buf, format="PNG")
            files["human_reference"] = buf.getvalue()
            require(
                sequence_digest(decode_png(files["human_reference"]))
                == target["sequence_sha256"],
                "Reference specimen does not reproduce its scored ink",
            )
            hashes = {}
            for key, data in files.items():
                member = f"{label}/{key}.png"
                out.writestr(ZipInfo(member), data, compress_type=ZIP_DEFLATED)
                hashes[member] = digest(data)
            receipt[label] = dict(
                id=case["id"],
                panel_index=i,
                donor_id=case["donor_id"],
                human_target_index=target["index"],
                files_sha256=hashes,
            )
    return receipt


def run(expected, *, work=WORK, public=PUBLIC, model=MODEL, protocol=PROTOCOL):
    from scripts.etym import prepare_decontext as source

    emission_bytes = (work / "emissions.json").read_bytes()
    require(digest(emission_bytes) == expected, "Frozen emissions hash mismatch")
    frozen = json.loads(emission_bytes)
    for field, path in (
        ("pixels_sha256", work / "pixels.zip"),
        ("weights_sha256", model),
        ("protocol_sha256", protocol),
        ("source_builder_sha256", Path(source.__file__)),
    ):
        require(file_digest(path) == frozen[field], f"Freeze binding mismatch: {field}")
    previous = public / "score.json"
    if previous.exists():
        require(
            json.loads(previous.read_bytes())["emissions_sha256"] == expected,
            "This result directory already contains a different scored freeze",
        )
    cases = frozen["cases"]
    sources = list(islice(source.inputs("dev"), 256))
    require(bool(sources), "Empty development cohort")
    public.mkdir(parents=True, exist_ok=True)
    with ZipFile(work / "pixels.zip") as archive, TemporaryDirectory(dir=public) as tmp:
        verify_pixels(cases, sources, archive)
        refs = list(islice(source.references("dev"), len(cases)))
        rows = [
            score_case(c, s, r) for c, s, r in zip(cases, sources, refs, strict=True)
        ]
        stage = Path(tmp)
        specimens = make_specimens(stage / "specimens.zip", rows, cases, refs, archive)
        result = dict(
            emissions_sha256=expected,
            pixels_sha256=frozen["pixels_sha256"],
            weights_sha256=frozen["weights_sha256"],
            protocol_sha256=frozen["protocol_sha256"],
            source_builder_sha256=frozen["source_builder_sha256"],
            reference_bank_sha256=file_digest(source.WORK / "dev.references.jsonl.gz"),
            scorer_sha256=file_digest(Path(__file__)),
            specimens=specimens,
            summary=summarize(rows),
            cases=rows,
        )
        if specimens:
            result["specimens_sha256"] = file_digest(stage / "specimens.zip")
        (stage / "score.json").write_text(json.dumps(result, indent=2) + "\n")
        if specimens:
            (stage / "specimens.zip").replace(public / "specimens.zip")
        (stage / "score.json").replace(public / "score.json")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emissions-sha256", required=True, help="Digest supplied at output freeze"
    )
    parser.add_argument(
        "--work", type=Path, default=WORK, help="Frozen emissions and pixel archive"
    )
    parser.add_argument(
        "--model", type=Path, default=MODEL, help="Fitted weights bound by emissions"
    )
    parser.add_argument(
        "--protocol", type=Path, default=PROTOCOL, help="Registered fit protocol"
    )
    parser.add_argument(
        "--public",
        type=Path,
        default=PUBLIC,
        help="Score and specimen directory for this fit",
    )
    args = parser.parse_args()
    run(
        args.emissions_sha256,
        work=args.work,
        model=args.model,
        protocol=args.protocol,
        public=args.public,
    )
