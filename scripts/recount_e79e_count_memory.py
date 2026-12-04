"""Recount E79e item 4 with the original frozen memory and setting-A prefix."""

import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from ilm import mixer
from scripts.e64_view_mixer import CHINESE
from scripts.gpu.train_beside_like_text import build_mixer
from scripts.operations_per_token import learner
from scripts.recount_e79_24_crossings import test_bpc
from scripts.recount_e79_24_mixture import (
    DATA,
    DEST,
    EVIDENCE,
    ROOT,
    RUN,
    TOKENIZER,
    check,
    read,
)

PREFIX = 6_477_372


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    bindings = {}

    def bind(path, expected=None):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if expected:
            check(digest == expected, f"Changed {path}")
        bindings[str(path.relative_to(ROOT))] = digest
        return digest

    bind(Path(__file__).resolve())
    bind(ROOT / "references/learner_over_like_text_early_curve_protocol.md")
    cert_path = EVIDENCE / "e66b_like_text/setting_A/verification.json"
    bind(cert_path)
    cert = read(cert_path)
    for file in ("scripts/gpu/train_beside_like_text.py", "ilm/mixer.py"):
        bind(ROOT / file, cert["code_sha256"][file])
    for file in (
        "scripts/e64_view_mixer.py",
        "scripts/e64_token_join.py",
        "scripts/operations_per_token.py",
    ):
        bind(ROOT / file)

    prior = DEST.with_name("early_crossings.json")
    bind(prior, "1f57bdeaed28ecff4ca64dba3062da1c56c42ae606bc59701f16e7227027126b")
    prior_recount = read(prior)
    early = DATA / "setting_A/plain_early"
    for name in ("activation.json", "qualification.json", "log.jsonl"):
        path = early / name
        bind(path, prior_recount["bindings"][str(path.relative_to(ROOT))])
    activation = read(early / "activation.json")
    qualification = read(early / "qualification.json")
    calibration = prior_recount["settings"]["A"]["calibration"]
    check(
        qualification["qualification"]["eligible"]
        and calibration["absolute_difference_bpc"] <= 0.05,
        "Early curve failed its 300-second calibration",
    )

    setting = DATA / "A"
    bind(setting / "manifest.json", cert["manifest_sha256"])
    manifest = read(setting / "manifest.json")
    bind(setting / "memory.npz", cert["memory_npz_sha256"])
    bind(setting / "memory.json", activation["memory_json_sha256"])
    memory = read(setting / "memory.json")
    check(
        memory["frozen_read_repeats"]
        and memory["seconds"] == cert["memory_train_pass_seconds"],
        "Memory repeat or timing mismatch",
    )
    with np.load(setting / "memory.npz", allow_pickle=False) as archive:
        probabilities = archive["test_frozen"].astype(np.float64)
    check(
        probabilities.shape == (manifest["test_tokens"],)
        and np.all((probabilities > 0) & (probabilities <= 1)),
        "Bad frozen probabilities",
    )
    scale = manifest["test_tokens"] / manifest["test_characters"]
    target = float(-np.log2(np.maximum(probabilities[1:], 1e-12)).mean() * scale)
    check(
        abs(memory["bits_per_character"]["test_frozen"] - target) < 1e-8,
        "Frozen loss mismatch",
    )

    bind(TOKENIZER, manifest["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(TOKENIZER))
    vocab = tok.get_vocab_size()
    train = np.load(setting / "train_tokens.npy", mmap_mode="r")
    check(train.shape == (manifest["train_tokens"],), "Training size mismatch")
    raw_hash = hashlib.sha256(memoryview(train)).hexdigest()
    check(raw_hash == manifest["sha256"]["train_tokens"], "Training IDs changed")
    prefix = train[:PREFIX]
    counts = np.bincount(prefix, minlength=vocab)

    def tokenize(text, *, add_special_tokens):
        return {
            "input_ids": tok.encode(text, add_special_tokens=add_special_tokens).ids
        }

    # Run the historical tree and view builders. Intercept only the final mutable model allocation.
    with patch.object(mixer, "Mixer") as allocate:
        build_mixer(train, vocab, tokenize, memory["mixer_bits"])
    allocate.assert_called_once()
    tree, table = allocate.call_args.args
    options = allocate.call_args.kwargs
    shape = RUN / "states/at_1048576/shape.npz"
    bind(shape.parent / "progress.json")
    bind(shape, read(shape.parent / "progress.json")["files_sha256"][shape.name])
    with np.load(shape, allow_pickle=False) as saved:
        for key, value in tree.items():
            check(
                np.array_equal(value, saved["tree_" + key]),
                f"Rebuilt tree mismatch at {key}",
            )
    e64_table = mixer.views(**CHINESE["views"])
    check(
        set(table) == set(e64_table)
        and all(np.array_equal(v, e64_table[k]) for k, v in table.items()),
        "E66b and E64 view tables differ",
    )
    check(
        all(options[k] == v for k, v in CHINESE["model"].items())
        and options["page_sign"] == 201
        and np.array_equal(options["content"], mixer.content_signs(counts)),
        "Constructor options differ",
    )

    cost = learner(table, tree, counts)
    nviews = len(table["chain"])
    per_question = 19 * nviews + 6 * (nviews + 3) + 30
    per_context = 4 * (
        nviews + np.count_nonzero(table["offs"]) + np.count_nonzero(table["auxc"])
    )
    path_sum = int(np.dot(counts, tree["length"]))
    independent = per_context + per_question * path_sum / len(prefix)
    check(
        nviews == 31
        and math.isclose(independent, cost["operations_per_token"], rel_tol=1e-14),
        "Independent path count disagrees",
    )
    memory_ops = len(train) * cost["operations_per_token"]
    all_counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(train), 1_000_000):
        all_counts += np.bincount(train[i : i + 1_000_000], minlength=vocab)
    full_path_sum = int(np.dot(all_counts, tree["length"]))

    net_path = EVIDENCE / "minimind_baseline/operations_per_token.json"
    bind(net_path, prior_recount["bindings"][str(net_path.relative_to(ROOT))])
    net = read(net_path)["network"]
    net_cost = 6 * (net["parameters"] + net["layers"] * net["width"] * net["window"])
    check(
        net_cost == net["operations_per_token_to_train"], "Network accounting mismatch"
    )
    curve = []
    for line in (early / "log.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        path = early / "evals" / f"step_{row['step']:08d}.npz"
        pin = qualification["evals_sha256"][path.name]
        score = test_bpc(path, pin, scale)
        bindings[str(path.relative_to(ROOT))] = pin
        check(
            row["tokens_seen"] == row["step"] * 16384
            and math.isclose(
                score, row["bits_per_character"]["test"]["network"], abs_tol=1e-8
            ),
            "Network log/array mismatch",
        )
        ops = row["tokens_seen"] * net_cost
        curve.append(
            dict(
                step=row["step"],
                tokens=row["tokens_seen"],
                trained_seconds=row["trained_seconds"],
                test_bpc=score,
                operations=ops,
                ratio_to_memory=ops / memory_ops,
            )
        )
        if score <= target:
            break
    check(
        len(curve) >= 2 and curve[-1]["test_bpc"] <= target < curve[-2]["test_bpc"],
        "Missing crossing",
    )
    result = dict(
        registered_item=4,
        setting="A",
        test_tokens=manifest["test_tokens"],
        scored_next_tokens=len(probabilities) - 1,
        test_characters=manifest["test_characters"],
        frozen_memory_bpc=target,
        memory_pass_seconds=memory["seconds"],
        constructor=dict(
            vocabulary=vocab,
            verified_tree_fields=sorted(tree),
            verified_view_fields=sorted(table),
            model_options=CHINESE["model"],
            page_sign=options["page_sign"],
        ),
        memory_cost=dict(
            **cost,
            operations_per_question=per_question,
            context_operations_per_token=int(per_context),
            prefix_tokens=len(prefix),
            prefix_ids_sha256=hashlib.sha256(memoryview(prefix)).hexdigest(),
            prefix_path_questions=path_sum,
            train_tokens=len(train),
            train_ids_sha256=raw_hash,
            prefix_weighted_pass_operations=memory_ops,
        ),
        full_stream_sensitivity=dict(
            path_questions=full_path_sum,
            operations_per_token=per_context
            + per_question * full_path_sum / len(train),
        ),
        network_operations_per_token=net_cost,
        curve_through_first_crossing=curve,
        calibration=calibration,
        bindings=bindings,
        scope="Single setting-A early curve and the weaker frozen E66b memory. Registered accounting "
        "weights tree paths by initialization-prefix frequency and charges the online count over "
        "the full pass. The sensitivity weights the same tree by full-stream token frequency. "
        "Count units include table reads, comparisons, hashes and multiply-adds. Initialization "
        "is outside the arithmetic tally and inside the measured memory pass. Energy was unmeasured.",
    )
    path = DEST.with_name("count_memory.json")
    raw = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        check(path.read_bytes() == raw, "Existing receipt differs")
    else:
        path.write_bytes(raw)
    print(json.dumps({k: v for k, v in result.items() if k != "bindings"}, indent=2))


if __name__ == "__main__":
    run()
