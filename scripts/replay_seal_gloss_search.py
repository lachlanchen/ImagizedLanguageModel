"""Compare exact gallery search on the registered original FIT CODH crops."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader, digest, dots
from ilm.seal_gloss_search import SealSearch
from scripts.etym import shuowen_codh_source as data


ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"
MODEL = ROOT / "models/seal_gloss_reader"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def dense_gallery(reader, fixed, embedding, allow):
    scores = (dots(reader.fixed, fixed) + dots(reader.embeddings, embedding)) * 0.5
    output = {}
    for scope, mask in (("open", allow), ("closed", allow & reader.closed)):
        ids = np.flatnonzero(mask)
        if len(ids):
            maximum = float(scores[ids].max())
            output[scope] = (ids[scores[ids] == maximum], maximum)
        else:
            output[scope] = (ids, None)
    return output


def benchmark(methods, args):
    output = {key: [] for key in methods}
    for repeat in range(6):
        for name in (methods if repeat % 2 == 0 else reversed(methods)):
            start = perf_counter()
            for arg in args:
                methods[name](*arg)
            output[name].append(perf_counter() - start)
    return dict(seconds=output, median_seconds={k: median(v) for k, v in output.items()})


def run(model_sha, fit_sha):
    assert len(os.sched_getaffinity(0)) == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert digest(MODEL / "fit.json") == model_sha
    release = json.loads((MODEL / "fit.json").read_bytes())
    assert release["bindings"][FIT.relative_to(ROOT).as_posix()] == fit_sha == digest(FIT)
    for path in ("ilm/seal_gloss_reader.py", "ilm/seal_gloss.py"):
        assert release["bindings"][path] == digest(ROOT / path)
    reader = SealReader.load(MODEL)
    refs = [r["ref"].encode() for r in reader.rows]
    assert refs == sorted(set(refs))
    start = perf_counter()
    index = SealSearch(reader)
    build_seconds = perf_counter() - start
    with gzip.open(FIT, "rt") as f:
        roster = {row["id"]: row for row in map(json.loads, f)}
    chosen = sorted(roster, key=str.encode)[:64]
    assert chosen
    cases, vectors, rows = [], [], []
    with data.crop_archive() as load:
        for member in chosen:
            raw = load(member)
            mask = canonical(raw)
            sha = sha256(mask.tobytes()).hexdigest()
            assert mask.any() and sha == roster[member]["canonical_sha256"]
            fixed, embedding = reader.query_vectors(mask)
            allowed = reader.hashes != sha
            assert np.any(~allowed)
            args = (fixed, embedding, allowed)
            oracle = dense_gallery(reader, *args)
            compact = index.search(*args, strict=False)
            strict = index.search(*args)
            full = reader.read(raw)
            assert encoded(full) == encoded(index.read(raw))
            detail = {}
            for scope, (ties, score) in oracle.items():
                assert np.array_equal(ties, compact.winners[scope])
                assert np.array_equal(ties, strict.winners[scope])
                assert encoded(strict.scores[scope]) == encoded(score)
                native = full["arms"][scope + "_learned"]
                if len(ties):
                    i = int(ties[0])
                    head = reader.rows[i]["head"]
                    assert head in strict.possible_heads[scope]
                    assert native["gloss"] in strict.possible_glosses[scope]
                    assert encoded(reader.record(head, i, strict.scores[scope])) == encoded(native)
                    shuffled = reader.record(reader.rotations[scope][head], i, strict.scores[scope])
                    assert encoded(shuffled) == encoded(full["arms"][scope + "_shuffled"])
                detail[scope] = dict(
                    eligible=strict.eligible[scope], retained=strict.survivors[scope],
                    exact_ties=ties.tolist(), possible_heads=len(strict.possible_heads[scope]),
                    possible_glosses=len(strict.possible_glosses[scope]),
                    compact_score_bit_equal=encoded(compact.scores[scope]) == encoded(score),
                )
            rows.append(dict(source_id=member, input_sha256=sha256(raw).hexdigest(),
                             canonical_sha256=sha, excluded=full["excluded"],
                             record_sha256=sha256(encoded(full)).hexdigest(),
                             strict_fallback=strict.dense_reason, compact_fallback=compact.dense_reason,
                             **detail))
            cases.append((raw,))
            vectors.append(args)

    gallery_times = benchmark({
        "exhaustive": lambda *args: dense_gallery(reader, *args),
        "compact": lambda *args: index.search(*args, strict=False),
        "strict": index.search,
    }, vectors)
    image_times = benchmark({"exhaustive": reader.read, "strict": index.read}, cases)
    return dict(model_sha256=model_sha, fit_roster_sha256=fit_sha,
                protocol_sha256=digest(ROOT / "references/seal_gloss_search_protocol.md"),
                index_sha256=digest(ROOT / "ilm/seal_gloss_search.py"), replay_sha256=digest(Path(__file__)),
                cpu=sorted(os.sched_getaffinity(0)), numpy=np.__version__, torch=str(torch.__version__),
                index_build_seconds=build_seconds,
                index_array_bytes=index.cell_norms.nbytes + index.occupancy.nbytes,
                gallery_rows=len(reader.rows),
                closed_rows=int(reader.closed.sum()), fit_query_count=len(rows),
                strict_fallbacks=Counter(r["strict_fallback"] or "none" for r in rows),
                compact_fallbacks=Counter(r["compact_fallback"] or "none" for r in rows),
                gallery_only=gallery_times, full_native=image_times,
                verified_all_exact_ties=True, verified_all_strict_scores=True,
                verified_complete_native_serialization=True, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-sha", required=True)
    cli.add_argument("--fit-sha", required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.model_sha, args.fit_sha), indent=2, ensure_ascii=False, allow_nan=False))
