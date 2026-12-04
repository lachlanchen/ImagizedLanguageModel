"""One-core FIT-only replay of word-surface pooling in the frozen definition writer."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import gzip
import json
import os
import platform
import resource
from pathlib import Path
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ilm import derivative_ink as ink
from ilm import derivative_mask_writer as motor


MODEL = Path("models/derivative_mask_writer")
DATA = Path("references/evidence/affix_definition_data")
PROTOCOL = Path("references/definition_surface_pool_audit_protocol.md")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def authenticate(path, expected):
    value = digest(path)
    if value != expected:
        raise ValueError(f"Digest mismatch at {path}")
    return value


@dataclass
class SlotBatch:
    gen: torch.Tensor
    ptr: torch.Tensor
    gate: torch.Tensor
    ids: torch.Tensor
    pad: torch.Tensor
    size: int

    def args(self):
        return self.gen, self.ptr, self.gate, self.ids, self.pad, self.size


def softmax64(values):
    exp = np.exp(values - values.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def enumerate_atoms(batch):
    """Return the full law, with one addition per active pointer address."""
    ids = batch.ids.numpy()[0]
    active = ~batch.pad.numpy()[0]
    prob = softmax64(batch.gen.numpy()[0].astype(np.float64))
    ptr = softmax64(batch.ptr.numpy()[0][:, active].astype(np.float64))
    gate = 1 / (1 + np.exp(-batch.gate.numpy().reshape(-1, 1).astype(np.float64)))
    total = np.zeros((len(prob), batch.size))
    total[:, :prob.shape[1]] = (1-gate) * prob
    address_masses = ptr * gate
    for address, key in enumerate(ids[active]):
        total[:, key] += address_masses[:, address]
    return total, prob, ptr, gate


def index_source(batch):
    """A small one-hot address-to-distinct-word matrix, reused across slots."""
    keys, inverse = torch.unique(batch.ids[0], sorted=True, return_inverse=True)
    index = torch.zeros(len(inverse), len(keys), dtype=batch.gen.dtype)
    index[torch.arange(len(inverse)), inverse] = 1
    return keys, index


def indexed_pool(batch, source_index):
    keys, matrix = source_index
    gate = batch.gate.reshape(1, -1, 1).sigmoid()
    generated = (1-gate) * batch.gen.softmax(-1)
    pointer = batch.ptr.masked_fill(batch.pad[:, None, :], -torch.inf).softmax(-1)
    out = torch.nn.functional.pad(generated, (0, batch.size-generated.shape[-1]))
    out[:, :, keys] += (pointer * gate) @ matrix
    return out


def gradient_errors(batch, target):
    total, p, c, g = enumerate_atoms(batch)
    ids = batch.ids.numpy()[0]
    active = ~batch.pad.numpy()[0]
    target = np.asarray(target)
    rows = np.arange(len(target))
    mass = total[rows, target, None]
    if not np.all(mass > 1e-30):
        raise ValueError("Gradient check requires a supported target above the loss floor")
    gen_matches = target[:, None] == np.arange(p.shape[1])
    copy_matches = target[:, None] == ids[active]
    r_gen = (1-g) * p * gen_matches / mass
    r_ptr = g * c * copy_matches / mass
    d_gen = r_gen.sum(axis=-1, keepdims=True)*p - r_gen
    d_ptr = np.zeros((len(target), len(ids)))
    d_ptr[:, active] = r_ptr.sum(axis=-1, keepdims=True)*c - r_ptr
    d_gate = g - r_ptr.sum(axis=-1, keepdims=True)
    gen, ptr, gate = (x.detach().clone().requires_grad_() for x in (batch.gen, batch.ptr, batch.gate))
    target_tensor = torch.tensor(target).reshape(1, -1)
    production = motor.attached_mass(gen, ptr, gate, batch.ids.clone(), batch.pad.clone(), target_tensor)
    pooled = motor.pool_surfaces(gen, ptr, gate, batch.ids.clone(), batch.pad.clone(), batch.size)
    pooled_target = pooled.gather(-1, target_tensor[:, :, None]).squeeze(-1)
    error = 0.0
    for loss in (production, pooled_target):
        grad = torch.autograd.grad(-loss.clamp_min(1e-30).log().sum(), (gen, ptr, gate))
        for actual, expected in zip(grad, [d_gen, d_ptr, d_gate], strict=True):
            difference = actual.numpy().reshape(expected.shape)-expected
            error = max(error, float(np.max(np.abs(difference))))
    return error


def maxima(values):
    return values == values.max(axis=-1, keepdims=True)


def record_batch(batch, source_index, counts, peaks):
    full = motor.pool_surfaces(*batch.args())[0].numpy()
    indexed = indexed_pool(batch, source_index)[0].numpy()
    oracle, p, _, gate = enumerate_atoms(batch)
    exact_max = maxima(oracle)
    base = (1-gate) * p
    shortlist = np.zeros_like(exact_max)
    shortlist[:, :p.shape[1]] = maxima(base)
    shortlist[:, batch.ids[0, ~batch.pad[0]].numpy()] = True
    assert (shortlist | ~exact_max).all()
    counts["shortlist_candidate_masses"] += int(shortlist.sum())
    production_max = maxima(full)
    counts["production_max_outside_float64_shortlist"] += int((production_max & ~shortlist).any(-1).sum())
    counts["active_slots"] += len(full)
    counts["source_position_visits"] += len(full)*int((~batch.pad[0]).sum())
    counts["candidate_masses_checked"] += full.size
    counts["multiple_exact_top_float64"] += int((exact_max.sum(-1) > 1).sum())
    counts["multiple_top_production"] += int((production_max.sum(-1) > 1).sum())
    if not np.all(np.isfinite(oracle)) or not np.isfinite(full).all() or not np.isfinite(indexed).all():
        raise ValueError("Nonfinite surface distribution")
    runner_up = np.partition(oracle, -2, axis=-1)[:, -2]
    counts["top_gap_at_most_1e-6"] += int((oracle.max(-1)-runner_up <= 1e-6).sum())
    counts["winner_differences_float64"] += int((full.argmax(-1) != oracle.argmax(-1)).sum())
    counts["winner_differences_indexed"] += int((full.argmax(-1) != indexed.argmax(-1)).sum())
    counts["top_tie_set_differences_float64"] += int((production_max != exact_max).any(-1).sum())
    counts["top_tie_set_differences_indexed"] += int((production_max != maxima(indexed)).any(-1).sum())
    for key, values in (("enumeration_mass", full-oracle), ("indexed_mass", full-indexed),
                        ("normalization", full.sum(-1, dtype=np.float64)-1)):
        peaks[key] = max(peaks[key], float(np.abs(values).max()))
    return oracle


def fixture():
    # Reuse the same colliding surfaces and check three different supervised targets.
    batch = SlotBatch(torch.zeros(1, 3, 3, dtype=torch.float64),
                      torch.zeros(1, 3, 5, dtype=torch.float64),
                      torch.tensor([[0., 0., -1.]], dtype=torch.float64),
                      torch.tensor([[1, 1, 3, 3, 0]]),
                      torch.tensor([[False, False, False, False, True]]), 5)
    counts, peaks = Counter(), Counter()
    oracle = record_batch(batch, index_source(batch), counts, peaks)
    assert np.all(oracle[:, 4] == 0)
    assert oracle[0, 1] > oracle[0, 3] > oracle[0, 0]
    assert oracle[0, 0] == oracle[0, 2]
    error = gradient_errors(batch, [1, 3, 0])
    eq = SlotBatch(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), torch.zeros(1, 1),
                   torch.tensor([[2, 3]]), torch.zeros(1, 2, dtype=torch.bool), 5)
    scores = motor.pool_surfaces(*eq.args())[0, 0]
    assert scores.argmax().item() == 0 and torch.equal(scores[:4], torch.full((4,), .25))
    assert torch.equal(indexed_pool(eq, index_source(eq)), motor.pool_surfaces(*eq.args()))
    # Sixteen generated singleton words/EOS have individually heavier addresses
    # than all 32 identical copy addresses. Only the pooled off-bank word wins.
    aliases = SlotBatch(torch.zeros(1, 1, 16), torch.zeros(1, 1, 32), torch.zeros(1, 1),
                        torch.full((1, 32), 16), torch.zeros(1, 32, dtype=torch.bool), 17)
    scores = motor.pool_surfaces(*aliases.args())[0, 0]
    assert scores.argmax().item() == 16 and scores[16].item() == .5
    assert .5/16 > .5/32 and float(scores[0]) == .5/16
    assert error < 1e-12 and peaks["enumeration_mass"] < 1e-12
    blocked = torch.tensor([[4, 4, 4]])
    gen, ptr, gate = (a.clone().requires_grad_() for a in (batch.gen, batch.ptr, batch.gate))
    missing = motor.attached_mass(gen, ptr, gate, batch.ids, batch.pad, blocked)
    assert (missing == 0).all()
    clipped = torch.autograd.grad(-missing.clamp_min(1e-30).log().sum(), (gen, ptr, gate))
    assert all(torch.count_nonzero(g) == 0 for g in clipped)
    checked = 0
    for length in range(5):
        for ref in product("abc", repeat=length):
            for budget in range(4):
                candidates = (out for n in range(budget+1) for out in product("ab", repeat=n))
                exact = min(word_distance(ref, out) for out in candidates)
                assert exact == length-min(budget, sum(w in "ab" for w in ref))
                checked += 1
    return dict(analytic_gradient_max_abs_error=error, mass_max_abs_error=peaks["enumeration_mass"],
                zero_gradient_for_clamped_unwritable_target=True, exhaustive_edit_cases=checked,
                individual_address_rank_of_first_winning_alias=17,
                tied_stop_and_three_content_surfaces=True, unsupported_surface_mass=0,
                padded_pointer_ignored=True)


def native_replay(writer, source):
    batches = []
    original = motor.pool_surfaces

    def capture(*args):
        batches.append(SlotBatch(*args))
        return original(*args)

    with patch.object(motor, "pool_surfaces", capture):
        output = writer.predict(source)
    if ink.read_answer(output["png"]) != output["text"]:
        raise ValueError("Frozen writer's visible output disagrees with its word sequence")
    trace = output["trace"]
    active = list(range(trace["count"]))
    for batch, stage in zip(batches, trace["stages"], strict=True):
        if active:
            # Copy only noncommitted slots at the start of this pass.
            yield active, SlotBatch(batch.gen[:, active], batch.ptr[:, active], batch.gate[:, active],
                                    batch.ids, batch.pad, batch.size)
        active = [i for i in active if i not in stage["committed"]]
    if active:
        raise ValueError("A production slot was never committed")


def word_distance(xs, ys):
    row = list(range(len(ys)+1))
    for i, x in enumerate(xs, 1):
        new = [i]
        for j, y in enumerate(ys, 1):
            new.append(min(row[j]+1, new[-1]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]


def benchmark(batches):
    before = perf_counter()
    cached = {}
    indices = []
    for batch in batches:
        identity = batch.ids.data_ptr()
        if identity not in cached:
            cached[identity] = index_source(batch)
        indices.append(cached[identity])
    index_seconds = perf_counter()-before

    def run(indexed):
        start = perf_counter()
        for batch, index in zip(batches, indices, strict=True):
            if indexed:
                indexed_pool(batch, index)
            else:
                motor.pool_surfaces(*batch.args())
        return perf_counter()-start

    run(False)
    run(True)
    times = {False: [], True: []}
    for i in range(5):
        for indexed in (bool(i%2), not bool(i%2)):
            times[indexed].append(run(indexed))
    size_bytes = sum(x.numel()*x.element_size() for index in cached.values() for x in index)
    return dict(index_bytes=size_bytes, production_seconds=times[False], preindexed_seconds=times[True],
                preindex_seconds_all_sources=index_seconds, source_indices=len(cached),
                production_over_preindexed=statistics.median(times[False])/statistics.median(times[True]))


def fit_replay(pin):
    receipt = MODEL / "fit.json"
    authenticate(receipt, pin)
    fit = json.loads(receipt.read_bytes())
    fit_path = DATA / "fit.jsonl.gz"
    fit_sha = digest(fit_path)
    if fit_sha != fit["bindings"][str(fit_path)]:
        raise ValueError("FIT bank is not authenticated by the frozen motor")
    runtime = Path(motor.__file__)
    if digest(runtime) != fit["bindings"]["ilm/derivative_mask_writer.py"]:
        raise ValueError("The production pooling code changed")
    writer = motor.Writer.load(MODEL)
    rows = {}
    with gzip.open(fit_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError("Duplicate source identifier")
            rows[row["id"]] = row
    roster = sorted(rows, key=str.encode)[:32]
    counts, peaks = Counter(), Counter()
    batches, hashes = [], []
    for key in roster:
        row = rows[key]
        source = ink.source(*(row[field] for field in ink.FIELDS))
        hashes.append(sha256(source).hexdigest())
        terms, _ = motor.source_words(source)
        _, _, extended = motor.source_addresses(terms, writer.lex, writer.output)
        vocab = dict(writer.output)
        vocab.update((w, len(writer.output)+1+i) for i, w in enumerate(extended))
        refs = []
        for text in row["definitions"]:
            ref = ink.read_answer(ink.answer(text)).split()
            if 0 < len(ref) < motor.MAX_TARGET:
                refs.append(ref)
        counts["sources"] += 1
        counts["eligible_reference_alternatives"] += len(refs)
        counts["duplicate_copy_occurrences"] += len(terms)-len(set(terms))
        counts["source_only_extension_words"] += len(extended)
        for step, (active, batch) in enumerate(native_replay(writer, source)):
            batches.append(batch)
            oracle = record_batch(batch, index_source(batch), counts, peaks)
            if step == 0:
                for ref in refs:
                    supported = [w for w in ref if w in vocab]
                    optimum = supported[:len(active)-1]
                    assert word_distance(ref, optimum) == len(ref) - len(optimum)
                    counts["canonical_best_edit_sum"] += len(ref)-len(optimum)
                    counts["references_with_unsupported_words"] += int(len(supported) < len(ref))
            # For each FIT sense compare the actual training target-only routine
            # at every available aligned slot to the independent complete law.
            for ref in refs:
                aligned = [(j, vocab.get(ref[i], batch.size) if i < len(ref) else 0)
                           for j, i in enumerate(active) if i <= len(ref)]
                if not aligned:
                    continue
                js, targets = map(list, zip(*aligned))
                target = torch.tensor(targets).reshape(1, -1)
                attached = motor.attached_mass(batch.gen[:, js], batch.ptr[:, js], batch.gate[:, js],
                                               batch.ids, batch.pad, target)[0].numpy()
                expected = np.array([oracle[j, y] if y < batch.size else 0 for j, y in aligned])
                peaks["attached_mass"] = max(peaks["attached_mass"], float(np.abs(attached-expected).max()))
                peaks["clamped_nll"] = max(peaks["clamped_nll"], float(np.max(np.abs(
                    np.log(np.maximum(attached.astype(np.float64), 1e-30)) -
                    np.log(np.maximum(expected, 1e-30))))))
                counts["aligned_reference_slots"] += len(targets)
                counts["floored_reference_slots"] += int((expected < 1e-30).sum())
            # One supported target per active slot on all four actual contexts.
            y = oracle.argmax(-1)
            peaks["gradient"] = max(peaks["gradient"], gradient_errors(batch, y))
    times = benchmark(batches)
    if peaks["enumeration_mass"] > 2e-6 or peaks["attached_mass"] > 2e-6 or peaks["gradient"] > 2e-5:
        raise ValueError(f"Probability or gradient mismatch: {peaks}")
    return dict(fit_sha256=pin, fit_files=fit["files"], fit_bank_sha256=fit_sha,
                audit_script_sha256=digest(Path(__file__)), runtime_sha256=digest(runtime),
                protocol_sha256=digest(PROTOCOL), native_fit_source_sha256=hashes,
                sources_in_bank=len(rows), generated_including_eos=len(writer.generated)+1,
                counts=dict(counts), max_abs_error=dict(peaks), timing=times,
                affinity=sorted(os.sched_getaffinity(0)), architecture=platform.machine(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch_version=torch.__version__,
                numpy_version=np.__version__, tensor_dtype=str(batches[0].gen.dtype))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("Pin this CPU replay to one core")
    torch.set_num_threads(1)
    result = dict(fixture=fixture())
    if args.fit_sha256:
        result["production"] = fit_replay(args.fit_sha256)
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(contents)
    else:
        print(contents, end="")


if __name__ == "__main__":
    main()
