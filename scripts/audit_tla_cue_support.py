"""Count possible paired decisions from frozen source PNGs and serialized lexical cues."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def compact(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(body):
    return sha256(body).hexdigest()


def file_digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio(n, d):
    return dict(numerator=n, denominator=d, value=n / d if d else None)


def serialize(cues, n_words):
    positions = {}
    previous = 0
    check(isinstance(cues, list), "Cue sequence must be an ordered list")
    for pair in cues:
        check(isinstance(pair, list) and len(pair) == 2, "Malformed cue position")
        pos, readings = pair
        check(
            isinstance(pos, int)
            and not isinstance(pos, bool)
            and previous < pos <= n_words,
            "Invalid nonempty-word position",
        )
        check(
            isinstance(readings, list)
            and readings
            and all(isinstance(s, str) and s for s in readings),
            "Missing or invalid German wording list",
        )
        previous = pos
        positions[pos] = readings
    return compact(cues), positions


def input_key(png_digest, cue):
    # Commit to the ordered pair of raw PNG bytes (via SHA-256) and literal
    # compact UTF-8 cue bytes. No concatenation of variable-width text fields.
    return digest(
        b"tla-visible-input-v1\0"
        + bytes.fromhex(png_digest)
        + len(cue).to_bytes(8, "big")
        + cue
    )


@dataclass(frozen=True)
class Pair:
    id: str
    component: str
    source: str
    left_key: str
    right_key: str
    changed: bool
    word_count: int
    changed_positions: int
    one_sided_positions: int
    # Kept private during counting; the public per-row evidence can be rebuilt
    # from the externally authenticated source and cue members.
    lemma_differences: int


def counts(rows, component_denominator):
    by_group = Counter(r.component for r in rows)
    differing = Counter(r.component for r in rows if r.changed)
    d = differing.total()
    check(component_denominator >= len(by_group), "Too few components in denominator")
    macro = (
        sum((Fraction(differing[g], n) for g, n in by_group.items()), Fraction())
        / len(by_group)
        if by_group
        else None
    )
    return dict(
        sources=len(rows),
        eligible_nonempty_components=len(by_group),
        identical_input_sources=len(rows) - d,
        distinct_input_sources=d,
        max_learned_only_whole=d,
        max_focal_only_whole=d,
        max_total_discordant=d,
        whole_credit_net_range=[-d, d],
        source_rate_ceiling=ratio(d, len(rows)),
        component_any_flip_ceiling=ratio(len(differing), component_denominator),
        equal_component_mean_source_rate_ceiling=(
            ratio(macro.numerator, macro.denominator) if macro is not None else None
        ),
    )


def selection(cohorts):
    choices = {}
    for split, rows in cohorts.items():
        qualified = defaultdict(list)
        for r in rows:
            if r.changed:
                qualified[r.component].append(r)
        groups = sorted(
            qualified,
            key=lambda g: (
                sha256(compact(["tla-cue-component-v1", split, g])).digest(),
                g.encode(),
            ),
        )
        choices[split] = [
            min(
                qualified[g],
                key=lambda r: (
                    sha256(compact(["tla-cue-source-v1", split, g, r.id])).digest(),
                    r.id.encode(),
                ),
            )
            for g in groups[:16]
        ]
    if min(map(len, choices.values())) < 16:
        return {split: [] for split in cohorts}
    return choices


def summarize(rows, panel, component_denominator):
    changed_groups = {r.component for r in rows if r.changed}
    differences = [r for r in rows if r.changed]
    unchanged = [r for r in rows if not r.changed]
    supported_components = [r for r in rows if r.component in changed_groups]

    def restricted(rs):
        return counts(rs, len({r.component for r in rs}))

    return dict(
        all_sources=counts(rows, component_denominator),
        given_cue_difference=restricted(differences),
        given_identical_cues=restricted(unchanged),
        given_changed_lemma=restricted([r for r in rows if r.lemma_differences]),
        given_no_changed_lemma=restricted([r for r in rows if not r.lemma_differences]),
        possible_additional_net_beyond_panel=len(differences) - len(panel),
        given_component_with_some_difference=restricted(supported_components),
        selected_panel=restricted(panel),
        source_rows_with_changed_lemma=sum(r.lemma_differences > 0 for r in rows),
        source_rows_with_changed_lemma_but_identical_cues=sum(
            r.lemma_differences > 0 and not r.changed for r in rows
        ),
        nonempty_word_positions=sum(r.word_count for r in rows),
        different_lemma_positions=sum(r.lemma_differences for r in rows),
        different_visible_wording_positions=sum(r.changed_positions for r in rows),
        positions_with_wording_on_one_side_only=sum(
            r.one_sided_positions for r in rows
        ),
    )


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "references/evidence"
PREPARATION = "references/evidence/tla_glossary_translation_data/preparation.json"


def rows_from(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def png_words(png):
    # Hash 32 × 32 native ink planes, preserving all physical white separators.
    with Image.open(BytesIO(png)) as im:
        check(
            im.format == "PNG" and im.mode == "L" and im.height == 32,
            "Invalid source PNG",
        )
        if im.width == 1 and im.getextrema() == (255, 255):
            return []
        check(im.width % 32 == 0, "Source PNG has partial cells")
        words = [[]]
        for x in range(0, im.width, 32):
            ink = im.crop((x, 0, x + 32, 32)).point(list(range(255, -1, -1))).tobytes()
            if any(ink):
                words[-1].append(digest(ink))
            else:
                words.append([])
    return words


def check_source(frozen, original, png, counters):
    src = digest(png)
    check(frozen["source"] == original["png_sha256"] == src, "Source pixels disagree")
    check(
        frozen["id"] == original["id"] and frozen["component"] == original["component"],
        "Cue row differs from source roster",
    )
    words = png_words(png)
    check(words == original["source"], "Source PNG fails reconstruction")
    offsets = []
    start = 0
    for slot, word in enumerate(words):
        if word:
            offsets.append((slot, start, start + len(word), digest(compact(word))))
        start += len(word) + 1
    predicted = frozen["words"]
    left, lm = serialize(frozen["context"], len(offsets))
    right, rm = serialize(frozen["focal"], len(offsets))
    changed = left != right
    check(
        isinstance(frozen["changed"], bool) and frozen["changed"] == changed,
        "Wrong change flag",
    )
    counters["words"] += len(offsets)
    n_ids = n_changed = n_one = 0
    for pos, (w, address) in enumerate(zip(predicted, offsets, strict=True)):
        check(
            pos == w["position"]
            and address == tuple(w[k] for k in ("word", "start", "end", "form_sha256")),
            "Word trace differs from native source",
        )
        context_wording, focal_wording = w["context_wording"], w["focal_wording"]
        check(
            lm.get(pos + 1, []) == context_wording
            and rm.get(pos + 1, []) == focal_wording,
            "Supplied cue differs from lexical record",
        )
        diff_id = w["context"] != w["focal"]
        n_ids += diff_id
        n_changed += context_wording != focal_wording
        n_one += bool(context_wording) != bool(focal_wording)
        counters["context_only_wording"] += bool(context_wording) and not focal_wording
        counters["focal_only_wording"] += bool(focal_wording) and not context_wording
        counters["context_has_wording"] += bool(context_wording)
        counters["focal_has_wording"] += bool(focal_wording)
    check(changed == bool(n_changed), "Serialized change lacks positional explanation")
    counters["different_ids"] += n_ids
    counters["different_wordings"] += n_changed
    return Pair(
        original["id"],
        original["component"],
        src,
        input_key(src, left),
        input_key(src, right),
        changed,
        len(offsets),
        n_changed,
        n_one,
        n_ids,
    )


def bound_file(folder, pins, name):
    path = folder / name
    check(file_digest(path) == pins[name], "Changed member " + name)
    return path


def audit(census_path, census_hash, prep_path, prep_hash, pair_table=None):
    check(
        file_digest(census_path) == census_hash and file_digest(prep_path) == prep_hash,
        "Unmatched external census or source seal",
    )
    census = json.loads(census_path.read_bytes())
    prep = json.loads(prep_path.read_bytes())
    check(
        census["bindings"].get(PREPARATION) == prep_hash,
        "Cue census does not bind source receipt",
    )
    cohorts = {}
    groups_total = {}
    seen_sources = set()
    seen_ids = set()
    seen_surfaces = set()
    for split in ("dev", "test"):
        groups = prep["panels"][split]
        groups_total[split] = (
            groups["previous_components_with_new_sources"]
            + groups["previous_components_without_new_sources"]
        )
        check(
            groups_total[split] == 64, "Incorrect original split component denominator"
        )
        roster = bound_file(
            prep_path.parent, prep["files"], split + ".sources.jsonl.gz"
        )
        archive = bound_file(prep_path.parent, prep["files"], split + ".sources.zip")
        cues = bound_file(census_path.parent, census["files"], split + ".cues.jsonl.gz")
        rows = cohorts[split] = []
        counters = Counter()
        with ZipFile(archive) as z:
            for c, original in zip(rows_from(cues), rows_from(roster), strict=True):
                r = check_source(c, original, z.read(original["member"]), counters)
                check(
                    r.source not in seen_sources and r.id not in seen_ids,
                    "Repeated source or address",
                )
                surface = digest(compact(original["source"]))
                check(surface not in seen_surfaces, "Repeated native source surface")
                seen_surfaces.add(surface)
                seen_sources.add(r.source)
                seen_ids.add(r.id)
                rows.append(r)
        counters.update(
            dict(
                sources=len(rows),
                components=len({r.component for r in rows}),
                changed_sources=sum(r.changed for r in rows),
                changed_components=len({r.component for r in rows if r.changed}),
            )
        )
        check(
            counters["components"] == groups["previous_components_with_new_sources"],
            "Source component count mismatch",
        )
        check(
            all(v == census["splits"][split].get(k, 0) for k, v in counters.items()),
            "Census counts disagree",
        )
    panels = selection(cohorts)
    passed = all(len(p) == 16 for p in panels.values())
    check(census["passed"] is passed, "Qualification mismatch")
    pairs = [
        dict(
            split=split,
            id=r.id,
            source_sha256=r.source,
            context_input_sha256=r.left_key,
            focal_input_sha256=r.right_key,
        )
        for split, rows in cohorts.items()
        for r in rows
    ]
    raw = b"".join(compact(r) + b"\n" for r in pairs)
    if pair_table is not None:
        pair_table.write_bytes(gzip.compress(raw, mtime=0))
    check(
        not (
            {r.component for r in cohorts["dev"]}
            & {r.component for r in cohorts["test"]}
        ),
        "Components shared across splits",
    )
    output = {
        s: summarize(rows, panels[s], groups_total[s]) for s, rows in cohorts.items()
    }
    return dict(
        census_sha256=census_hash,
        source_preparation_sha256=prep_hash,
        pair_ledger_uncompressed_sha256=digest(raw),
        both_splits_qualified=passed,
        panel_id_order_sha256={
            s: digest(compact([r.id for r in rows])) for s, rows in panels.items()
        },
        all_sources_pooled=counts(
            cohorts["dev"] + cohorts["test"], sum(groups_total.values())
        ),
        splits=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--census",
        type=Path,
        default=DEFAULT_ROOT / "tla_lexical_cue_release/census.json",
    )
    p.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_ROOT / "tla_glossary_translation_data/preparation.json",
    )
    p.add_argument("--census-sha256", required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument(
        "--pair-ledger",
        type=Path,
        help="Optional gzip of source-bound input pair digests",
    )
    args = p.parse_args()
    print(
        json.dumps(
            audit(
                args.census,
                args.census_sha256,
                args.source,
                args.source_sha256,
                args.pair_ledger,
            ),
            indent=2,
        )
    )
