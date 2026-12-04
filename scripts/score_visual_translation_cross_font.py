"""Rank frozen Chinese source vectors against the earlier authenticated English reference groups."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from scripts import freeze_visual_translation_cross_font as run

data, H, require = run.data, run.H, run.require
OUT = run.OUT
SEAL = "df80b62b978529cccdc7c3c34d324e8000190e0a61c8e163229081639f8b1c4d"
REFERENCE_LEDGER = (
    run.ROOT
    / "references/evidence/visual_sentence_translation_assessment/scores.jsonl.gz"
)
LEDGER_SHA = "d95314708e4306e884a3fa62c3f94d39ced11668581663b66741b25a2dafd318"


def rank(q, groups, index):
    q = q.astype(np.float64)
    n = np.linalg.norm(q)
    if n:
        q = q / n
    starts = np.cumsum([0] + [len(g) for g in groups[:-1]])
    mat = np.concatenate(groups)
    values = mat @ q
    maxima = np.maximum.reduceat(values, starts)
    own = maxima[index]
    r = int(sum(maxima >= own))
    scalar = np.array([max(math.fsum((v * q).tolist()) for v in g) for g in groups])
    direct = int(sum(scalar >= scalar[index]))
    error = float(np.max(np.abs(scalar - maxima)))
    require(r == direct and error < 1e-12, "Scalar ranking differs")
    return dict(
        rank=r,
        reciprocal_rank=1 / r,
        own_cosine=float(own),
        tied_rivals=int(sum(maxima == own)) - 1,
        scalar_max_drift=error,
        available=True,
    )


def coverage(cases, glyphs):
    seen = [glyphs[ch] for row in cases for ch in row["chars"]]
    by_key = defaultdict(list)
    for g in seen:
        by_key[g["sans"]].append(g)

    def tier(group):
        shapes = {g["sans"] for g in group}
        return dict(
            positions=len(group),
            exact_positions=sum(g["correct"] for g in group),
            distinct_original_shapes=len(shapes),
            distinct_always_exact=sum(
                all(x["correct"] for x in by_key[k]) for k in shapes
            ),
            distinct_ever_exact=sum(
                any(x["correct"] for x in by_key[k]) for k in shapes
            ),
        )

    serif_aliases = defaultdict(set)
    for g in seen:
        if g["serif"]:
            serif_aliases[g["serif"]].add(g["char"])
    return dict(
        all=tier(seen),
        in_fit=tier([g for g in seen if g["fit"]]),
        outside_fit=tier([g for g in seen if not g["fit"]]),
        distinct_codepoints=len({g["char"] for g in seen}),
        missing_positions=sum(g["serif"] is None for g in seen),
        missing_sources=sum(bool(r["missing"]) for r in cases),
        sources_with_outside_fit=sum(
            any(not glyphs[c]["fit"] for c in r["chars"]) for r in cases
        ),
        physically_changed_positions=sum(
            g["serif"] is not None and g["serif"] != g["sans"] for g in seen
        ),
        raw_serif_positions_matching_a_fit_key=sum(
            g["serif"] in fit_keys() for g in seen
        ),
        changed_source_pngs=sum(
            r["png"].get("serif") != r["png"]["sans"] for r in cases if not r["missing"]
        ),
        exact_resolved_source_pngs=sum(
            r["png"].get("resolved") == r["png"]["sans"] for r in cases
        ),
        exact_descriptor_tie_positions=sum(g["top_prototypes"] > 1 for g in seen),
        distinct_serif_tiles_tied=len(
            {g["serif"] for g in seen if g["top_prototypes"] > 1}
        ),
        original_multi_label_positions=sum(
            len(g["original_possible_labels"]) > 1 for g in seen
        ),
        mapped_multi_label_positions=sum(
            len(g["mapped_possible_labels"]) > 1 for g in seen
        ),
        distinct_labels_colliding_in_sans=sum(
            len({g["char"] for g in group}) > 1 for group in by_key.values()
        ),
        distinct_serif_shapes_with_multiple_panel_readings=sum(
            len(chars) > 1 for chars in serif_aliases.values()
        ),
    )


@lru_cache(maxsize=1)
def fit_keys():
    return set(data.palette())


def summarize(rows):
    metrics = {}
    for name in run.ARMS:
        records = [r["ranking"][name] for r in rows]
        ranks = [r["rank"] for r in records]
        metrics[name] = dict(
            available=sum(r["available"] for r in records),
            top1=sum(r == 1 for r in ranks),
            top8=sum(r <= 8 for r in ranks),
            mean_reciprocal_rank=float(
                np.mean([r["reciprocal_rank"] for r in records])
            ),
            median_rank=float(np.median(ranks)),
        )
    changes = {}
    for a, b in combinations(run.ARMS, 2):
        x = np.array([r["ranking"][a]["rank"] for r in rows])
        y = np.array([r["ranking"][b]["rank"] for r in rows])
        changes[b + "_vs_" + a] = dict(
            top1_gains=int(sum((x != 1) & (y == 1))),
            top1_losses=int(sum((x == 1) & (y != 1))),
            both_top1=int(sum((x == 1) & (y == 1))),
            neither_top1=int(sum((x != 1) & (y != 1))),
            improved=int(sum(y < x)),
            same=int(sum(y == x)),
            worse=int(sum(y > x)),
        )
    return dict(n=len(rows), metrics=metrics, paired=changes)


def score():
    require(H(OUT / "freeze.json") == SEAL, "Wrong source-vector freeze")
    require(H(REFERENCE_LEDGER) == LEDGER_SHA, "Wrong reference address ledger")
    receipt = json.loads((OUT / "freeze.json").read_bytes())
    for name, h in receipt["files"].items():
        require(H(OUT / name) == h, "Changed frozen input " + name)
    cases = json.loads((OUT / "sources.json").read_bytes())
    g = json.loads((OUT / "glyphs.json").read_bytes())
    arrays = np.load(OUT / "students.npz", allow_pickle=False)
    cache = data.cache.Targets(data.cache.DEFAULT, expected_sha256=data.CACHE_SHA)
    domain_refs = defaultdict(list)
    lookup = {}
    for ref in data.native.read_rows(REFERENCE_LEDGER):
        group = []
        for rid, i in zip(ref["original_ids"], ref["teacher_indices"], strict=True):
            require(cache.rows[rid] == ("translation", i), "Reference index mismatch")
            v = cache[rid].astype(np.float64)
            n = np.linalg.norm(v)
            require(n > 0 and np.isfinite(n), "Invalid reference vector")
            group.append(v / n)
        d = ref["domain"]
        lookup[ref["id"]] = (d, len(domain_refs[d]), ref["ranks"]["genuine"]["rank"])
        domain_refs[d].append(np.stack(group))
    require(
        len(lookup) == 256 and all(len(v) == 128 for v in domain_refs.values()),
        "Wrong original comparison groups",
    )
    rows = []
    for i, c in enumerate(cases):
        d, j, prior = lookup[c["id"]]
        require(d == c["domain"], "Wrong reference domain")
        ranks = {}
        for name in run.ARMS:
            if name in c["png"]:
                ranks[name] = rank(arrays[name][i], domain_refs[d], j)
            else:
                ranks[name] = dict(
                    rank=128,
                    reciprocal_rank=0.0,
                    own_cosine=None,
                    tied_rivals=None,
                    scalar_max_drift=None,
                    available=False,
                )
        require(ranks["sans"]["rank"] == prior, "Prior canonical rank differs")
        rows.append(dict(id=c["id"], domain=d, reference_group_index=j, ranking=ranks))
    grouped = {}
    for domain in ("tatoeba", "kaikki", "all"):
        subset = [r for r in rows if domain == "all" or r["domain"] == domain]
        selected = [r for r in cases if domain == "all" or r["domain"] == domain]
        grouped[domain] = summarize(subset) | dict(
            coverage=coverage(selected, g["glyphs"])
        )
    # Replay the first renderable source per domain through the standalone resolver.
    replays = []
    with TemporaryDirectory() as tmp, ZipFile(OUT / "sources.zip") as archive:
        d = Path(tmp)
        for domain in ("tatoeba", "kaikki"):
            c = next(
                (r for r in cases if r["domain"] == domain and "serif" in r["png"]),
                None,
            )
            if c:
                (d / "in.png").write_bytes(archive.read(c["png"]["serif"] + ".png"))
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.resolve_visual_translation_ink",
                        "--source",
                        str(d / "in.png"),
                        "--output",
                        str(d / "out.png"),
                    ],
                    check=True,
                )
                require(
                    (d / "out.png").read_bytes()
                    == archive.read(c["png"]["resolved"] + ".png"),
                    "Native CLI resolver differs",
                )
                replays.append(dict(id=c["id"], domain=domain, sha256=H(d / "out.png")))
    data.corpus.dump(OUT / "ranks.json", rows)
    result = dict(
        freeze_sha256=SEAL,
        reference_ledger_sha256=LEDGER_SHA,
        translation_cache_sha256=data.CACHE_SHA,
        implementation_sha256=H(Path(__file__)),
        ranks_sha256=H(OUT / "ranks.json"),
        canonical_byte_identical=sum(c["canonical_byte_identical"] for c in cases),
        canonical_max_abs_vs_original=max(c["canonical_max_abs"] for c in cases),
        canonical_rank_reproduced=len(rows),
        fit_prototypes=receipt["prototypes"],
        fit_physical_shapes_with_multiple_upstream_labels=len(
            g["fit_shape_label_aliases"]
        ),
        english_alternatives_by_domain={
            k: sum(map(len, v)) for k, v in domain_refs.items()
        },
        domains=grouped,
        standalone_resolver_replays=replays,
    )
    data.corpus.dump(OUT / "result.json", result)
    print("Cross-font ranks", H(OUT / "result.json"))


if __name__ == "__main__":
    score()
