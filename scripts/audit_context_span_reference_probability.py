"""Post-hoc exact surface likelihood audit on the frozen real-context development block."""

from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from PIL import Image
import torch

from ilm.visual_lm.context_span_writer import SpanWriter
from ilm.visual_lm.standalone_page import unpack
from scripts.etym import prepare_decontext as data
from scripts.score_standalone_sentence import decode_png, text_keys
from scripts.train_context_span_writer import MODEL, ROOT, WORK, file_hash, require
from scripts.train_standalone_sentence import sequence_hash, save
from scripts.write_context_span_writer import restore

OUT = ROOT / "references/evidence/context_span_reference_probability"
PROTOCOL = ROOT / "references/context_span_reference_probability_protocol.md"
SCORE = ROOT / "references/evidence/context_span_writer/score.json"
NEAR = 1e-6
PINS = {
    SCORE: "d61a64effe6f4f22600e7a584a35154e17d65d77562dc2c9a2cb07dc2131dde2",
    WORK
    / "freeze.json": "46d9741f118eeaa068a35028eb94ec362b8346f4824854a207a9f189db3c5208",
    MODEL: "1b4588216958a0ac24c4ba0b8c35bc8346cc3d09088b9bb1e1b75c3647f84fe1",
    PROTOCOL: "f581261c9ad02928ef1d750799c2b5f6afe5444a1b0dff8b9f4904fc3e9ccf62",
}


class SurfaceScores:
    def __init__(self, example, tables):
        self.example = example
        self.tables = tables
        require(
            all(t.dtype == torch.float32 for t in tables),
            "Original tables must be float32",
        )
        self.double = tuple(t.double() for t in tables)
        self.g, self.d, self.c = (t.exp().numpy() for t in self.double)
        self.total_mass = math.fsum(
            [
                self.g[0],
                *(
                    g * math.fsum(d) * math.fsum(c)
                    for g, d, c in zip(self.g[1:], self.d, self.c, strict=True)
                ),
            ]
        )
        self.cache = {}

    def inspect(self, words):
        if words not in self.cache:
            ids = SpanWriter.route_ids(self.example, words)
            keep = words == self.example.page.sentence
            native = SpanWriter.surface_score(self.tables, ids, keep)
            record = None
            if native is not None:
                promoted = SpanWriter.surface_score(self.double, ids, keep).item()
                r, c = ids.numpy()
                # Probability-space recount adds the keep branch once and uses a
                # product, instead of summing the path log masses with logsumexp.
                total = math.fsum(
                    [
                        self.g[0] if keep else 0.0,
                        *(
                            g * math.fsum(d[r] * ins[c])
                            for g, d, ins in zip(
                                self.g[1:], self.d, self.c, strict=True
                            )
                        ),
                    ]
                )
                record = dict(
                    logp64=promoted,
                    logp32=native.item(),
                    logp_product=math.log(total),
                    direct_keep=keep,
                    address_pairs=ids.shape[1],
                )
            self.cache[words] = record
        return self.cache[words]


def proposals(example, tables):
    _, ds, cs = tables
    words = {example.page.sentence: None}
    for rem, ins in zip(ds, cs, strict=True):
        top_d = rem.argsort(descending=True, stable=True)[:3].tolist()
        top_c = ins.argsort(descending=True, stable=True)[:3].tolist()
        for d in top_d:
            for c in top_c:
                words[example.paths.paint(d, c)] = None
    return list(words)


def member(archive, name, expected):
    raw = archive.read(name)
    require(sha256(raw).hexdigest() == expected, "Modified PNG")
    return raw


def audit_page(model, archive, emission, original, ref, index):
    ident = emission["id"]
    require(
        ident == original["id"] == ref["id"] and original["manifest_index"] == index,
        "Page join failed",
    )
    require(
        original["status"] == emission["status"] == "ok",
        "Expected the 256 frozen rendered pages",
    )
    require(
        original["source_sha256"] == emission["source_sha256"], "Changed source address"
    )
    with Image.open(
        BytesIO(member(archive, emission["source"], original["source_sha256"]))
    ) as im:
        page, palette = unpack(im)
    example = model.prepare(page, palette)
    tables = model.log_tables(example)
    scores = SurfaceScores(example, tables)
    candidates = proposals(example, tables)
    require(
        candidates == [tuple(c) for c in emission["candidates"]],
        "Ordered proposal replay failed",
    )
    candidate_hashes = [sequence_hash(c) for c in candidates]
    require(
        sorted(candidate_hashes) == emission["reachable"]
        and sequence_hash(sorted(candidate_hashes)) == original["shortlist_sha256"],
        "Candidate hash mismatch",
    )
    native = max(candidates, key=lambda c: scores.inspect(c)["logp32"])
    promoted = max(candidates, key=lambda c: scores.inspect(c)["logp64"])
    a = emission["arms"]["trained"]
    require(
        a["sha256"] == original["output_sha256"]["trained"]
        and native == tuple(a["sequence"])
        and native == tuple(decode_png(member(archive, a["image"], a["sha256"])))
        and sequence_hash(native) == original["sequence_sha256"]["trained"],
        "Archived winner replay failed",
    )
    winner = scores.inspect(native)["logp64"]
    shelf = [
        dict(sequence_sha256=h, **scores.inspect(c))
        for h, c in zip(candidate_hashes, candidates, strict=True)
    ]
    available = scores.total_mass - math.fsum(math.exp(r["logp64"]) for r in shelf)
    require(available >= -1e-12, "Shortlisted mass exceeds model mass")
    targets = []
    for j, (wording, t) in enumerate(
        zip(ref["targets"], original["targets"], strict=True)
    ):
        require(
            t["index"] == j
            and sha256(wording.encode()).hexdigest() == t["text_sha256"],
            "Target order/hash mismatch",
        )
        address = t["sequence_sha256"]
        if address is None:
            try:
                visible = text_keys(wording)
            except ValueError:
                visible = []
            require(not visible, "Previously unavailable target now renders")
            targets.append(
                dict(
                    index=j,
                    text_sha256=t["text_sha256"],
                    sequence_sha256=None,
                    score=None,
                )
            )
            continue
        words = tuple(text_keys(wording))
        require(sequence_hash(words) == address, "Changed target pixels")
        score = scores.inspect(words)
        require(
            (score is not None) == t["motor_reachable"]
            and (words in candidates) == t["shortlisted"]
            and (words == native) == t["exact"]["trained"],
            "Recomputed motor, shortlist or equality mismatch",
        )
        targets.append(
            dict(
                index=j,
                text_sha256=t["text_sha256"],
                sequence_sha256=address,
                score=score,
                shortlisted=words in candidates,
                equals_winner=words == native,
                gap=None if score is None else score["logp64"] - winner,
            )
        )
    require(
        any(t["score"] is not None for t in targets) == original["motor_reachable"]
        and any(t.get("shortlisted") for t in targets) == original["shortlisted"]
        and any(t.get("equals_winner") for t in targets)
        == original["exact"]["trained"],
        "Page status mismatch",
    )
    return dict(
        id=ident,
        manifest_index=index,
        stage=original["stage"],
        winner=sequence_hash(native),
        winner_logp64=winner,
        double_shortlist_winner=sequence_hash(promoted),
        total_mass=scores.total_mass,
        outside_shortlist_mass=available,
        certified_global=math.exp(winner) > available + 1e-12,
        all_feasible_change=original["all_feasible_change"],
        targets=targets,
        shortlist=shelf,
    )


def comparison(gap):
    return "higher" if gap > 0 else "lower" if gap < 0 else "tied"


def compare_entries(pairs):
    counts = Counter(comparison(gap) for gap, _ in pairs)
    return {
        **{k: counts[k] for k in ("higher", "tied", "lower")},
        "equal_surface_ties": sum(g == 0 and same for g, same in pairs),
        "distinct_surface_ties": sum(g == 0 and not same for g, same in pairs),
        "higher_within_1e_6": sum(0 < g <= NEAR for g, _ in pairs),
        "lower_within_1e_6": sum(-NEAR <= g < 0 for g, _ in pairs),
    }


def summarize(rows):
    all_refs, best_pages = [], []
    unrendered = unreachable = duplicates = 0
    for row in rows:
        distinct = {
            t["sequence_sha256"]: t
            for t in row["targets"]
            if t["sequence_sha256"] is not None
        }
        unrendered += sum(t["sequence_sha256"] is None for t in row["targets"])
        duplicates += sum(
            t["sequence_sha256"] is not None for t in row["targets"]
        ) - len(distinct)
        unreachable += sum(t["score"] is None for t in distinct.values())
        pairs = [
            (t["gap"], t["equals_winner"])
            for t in distinct.values()
            if t["score"] is not None
        ]
        all_refs.extend(pairs)
        if pairs:
            # When equal maxima include the winner, the page is already exact.
            best_pages.append(max(pairs))
    return dict(
        pages=len(rows),
        without_reachable_reference=len(rows) - len(best_pages),
        feasible_target_strings=sum(len(r["targets"]) for r in rows),
        unrenderable_strings=unrendered,
        duplicate_rendered_targets=duplicates,
        unreachable_surfaces=unreachable,
        reachable_surfaces=len(all_refs),
        references=compare_entries(all_refs),
        pages_with_reachable_best=compare_entries(best_pages),
        greatest_best_reference_gap=max((g for g, _ in best_pages), default=None),
        least_best_reference_gap=min((g for g, _ in best_pages), default=None),
        global_winner_certificates=sum(r["certified_global"] for r in rows),
    )


@torch.inference_mode()
def run():
    start = monotonic()
    require(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for p, expected in PINS.items():
        require(file_hash(p) == expected, f"Binding mismatch: {p}")
    old = json.loads(SCORE.read_bytes())
    freeze = json.loads((WORK / "freeze.json").read_bytes())
    images = WORK / "neural/pixels.zip"
    ledger = WORK / "neural/emissions.json"
    refs_path = data.WORK / "dev.references.jsonl.gz"
    require(
        old["manifest"] == dict(split="dev", start=256, count=256),
        "Unexpected evaluation block",
    )
    require(
        file_hash(ledger)
        == freeze["files"]["neural/emissions.json"]
        == old["neural_emissions_sha256"]
        and file_hash(images)
        == freeze["files"]["neural/pixels.zip"]
        == old["neural_pixels_sha256"]
        and file_hash(refs_path) == old["reference_bank_sha256"],
        "Inputs differ from primary score",
    )
    outputs = json.loads(ledger.read_bytes())["cases"]
    model = restore(MODEL)
    with ZipFile(images) as archive, gzip.open(refs_path, "rb") as f:
        refs = map(json.loads, islice(f, 256, 512))
        rows = [
            audit_page(model, archive, e, o, r, i)
            for i, (e, o, r) in enumerate(
                zip(outputs, old["cases"], refs, strict=True), 256
            )
        ]
    missing = [r for r in rows if r["stage"] == "shortlist_missed"]
    require(len(rows) == 256 and len(missing) == 33, "Incorrect primary strata")
    summaries = {
        name: summarize(subset)
        for name, subset in (
            ("whole_block", rows),
            ("shortlist_missed", missing),
            ("change_required", [r for r in rows if r["all_feasible_change"]]),
        )
    }
    measures = [
        s
        for r in rows
        for s in [*r["shortlist"], *(t["score"] for t in r["targets"] if t["score"])]
    ]
    numeric = dict(
        max_abs_logp32_vs_logp64=max(abs(s["logp32"] - s["logp64"]) for s in measures),
        max_abs_logp64_vs_log_product=max(
            abs(s["logp64"] - s["logp_product"]) for s in measures
        ),
        max_abs_table_mass_minus_one=max(abs(r["total_mass"] - 1) for r in rows),
        promoted_shortlist_winner_changes=sum(
            r["winner"] != r["double_shortlist_winner"] for r in rows
        ),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "result.json").exists(), "Result already sealed")
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        blob = b"".join(
            (json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n").encode()
            for r in rows
        )
        (stage / "pages.jsonl.gz").write_bytes(gzip.compress(blob, mtime=0))
        result = dict(
            summaries=summaries,
            numerical=numeric,
            reconciliation=dict(
                ordered_shortlists_and_winners=len(rows),
                motor_reachable_pages=old["summary"]["full_motor_ceiling"],
                shortlisted_pages=old["summary"]["shortlist_ceiling"],
                exact_pages=old["summary"]["exact"]["trained"],
                target_indices=sum(len(r["targets"]) for r in rows),
                mismatches=0,
            ),
            near_log_units=NEAR,
            certificate_slack=1e-12,
            stage_counts=dict(Counter(r["stage"] for r in rows)),
            files={str(p.relative_to(ROOT)): v for p, v in PINS.items()},
            reference_bank_sha256=old["reference_bank_sha256"],
            pages_sha256=file_hash(stage / "pages.jsonl.gz"),
            script_sha256=file_hash(Path(__file__)),
            seconds=monotonic() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save(stage / "result.json", result)
        (stage / "pages.jsonl.gz").replace(OUT / "pages.jsonl.gz")
        (stage / "result.json").replace(OUT / "result.json")
        print(json.dumps({"summaries": summaries, "numeric": numeric}, indent=2))


if __name__ == "__main__":
    run()
