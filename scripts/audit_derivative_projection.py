"""Test active-position word projections on the real FIT word bank before optimization."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import MAX_SOURCE, MAX_TARGET, Network, attached_mass, source_addresses, source_words
from scripts.etym import affix_definition_data as data
from scripts.train_derivative_mask_writer import SEED


OUT = data.ROOT / "references/evidence/derivative_mask_projection/result.json"


def material():
    generated, observed = set(), set()
    lengths, examples = [], []
    for row in data.train():
        senses = [s.split() for s in row["definitions"] if 0 < len(s.split()) < MAX_TARGET]
        if not senses:
            continue
        lengths.append([len(s) + 1 for s in senses])
        visible = " ".join(row[k] for k in ink.FIELDS).split()[:MAX_SOURCE]
        observed.update(visible)
        for s in senses:
            generated.update(s)
        if len(examples) < 8:
            page = ink.source(*(row[k] for k in ink.FIELDS))
            words, fields = source_words(page)
            target = ink.read_answer(ink.answer(" ".join(senses[0]))).split()
            if words != visible or target != senses[0] or sha256(page).hexdigest() != row["source"]:
                raise ValueError("Incorrect fixture pixels")
            examples.append((row["id"], words, fields, target))
    bank = sorted(generated)
    all_words = bank + sorted(observed - generated)
    lex = {w: i + 2 for i, w in enumerate(all_words)}
    output = {w: i + 1 for i, w in enumerate(bank)}
    features = np.zeros((len(all_words) + 2, ink.FEATURES), dtype=np.float32)
    # Only these lexical rows are read during this batch; the full parameter and logit shapes are retained.
    for _, words, _, target in examples:
        for w in set(words + target):
            features[lex[w]] = ink.spelling(w)
    m = max(len(e[1]) for e in examples)
    n = max(len(e[3]) + 1 for e in examples)
    ids = torch.zeros((len(examples), m), dtype=torch.long)
    source_ids, fields = torch.zeros_like(ids), torch.zeros_like(ids)
    src_pad = torch.ones_like(ids, dtype=torch.bool)
    targets = torch.zeros((len(examples), n), dtype=torch.long)
    draft_pad = torch.ones_like(targets, dtype=torch.bool)
    rng = np.random.default_rng(SEED)
    masked = torch.zeros_like(draft_pad)
    for j, (_, words, tags, gold) in enumerate(examples):
        source, addresses, _ = source_addresses(words, lex, output)
        size = len(gold) + 1
        ids[j, :len(words)] = torch.tensor(source)
        source_ids[j, :len(words)] = torch.tensor(addresses)
        fields[j, :len(words)] = torch.tensor(tags)
        src_pad[j, :len(words)] = False
        targets[j, :size-1] = torch.tensor([output[w] for w in gold])
        draft_pad[j, :size] = False
        chosen = rng.random(size) < rng.uniform(.15, 1.)
        if j == 0:
            chosen[:] = True
        elif j == 1:
            chosen[:] = np.arange(size) % 2 == 0
        if not chosen.any():
            chosen[0] = True
        masked[j, :size] = torch.from_numpy(chosen)
    torch.manual_seed(SEED)
    net = Network(features, len(bank) + 1)
    batch = (ids, source_ids, fields, src_pad, targets, masked, draft_pad)
    return net, batch, lengths, [e[0] for e in examples]


def step(net, batch, active):
    ids, source_ids, fields, src_pad, targets, masked, draft_pad = batch
    net.zero_grad(set_to_none=True)
    torch.manual_seed(SEED + 1)
    state, length = net.encode(ids, fields, src_pad)
    draft = net.embed(targets + 1)
    if active:
        probs = net.supervised_mass(state, src_pad, draft, masked, draft_pad, source_ids, targets)
        word_sum = -probs.clamp_min(1e-30).log().sum()
    else:
        gen, copy, gate = net.decode(state, src_pad, draft, masked, draft_pad)
        probs = attached_mass(gen, copy, gate, source_ids, src_pad, targets)
        word_sum = -(probs.clamp_min(1e-30).log() * masked).sum()
        probs = probs[masked]
    total = word_sum / masked.sum() + .3 * F.cross_entropy(length, (~draft_pad).sum(1)-1)
    total.backward()
    return total.detach(), probs.detach()


def schedule(lengths):
    rng = np.random.default_rng(SEED)
    dense = valid = 0
    occurrences = Counter()
    for sweep in range(40):
        order = rng.permutation(len(lengths))
        for i in range(0, len(order), 64):
            sizes = [lengths[j][sweep % len(lengths[j])] for j in order[i:i+64]]
            dense += len(sizes) * max(sizes)
            valid += sum(sizes)
            occurrences.update(sizes)
    expected = sum(count * (.25*n + .75*(.575*n + .85**n/(n+1))) for n, count in occurrences.items())
    return dict(dense=dense, valid=valid, expected_masked=expected)


def verify(net, batch, *, rtol, atol):
    loss, ref = step(net, batch, False)
    grads = {k: p.grad.detach().clone() for k, p in net.named_parameters()}
    candidate, selected = step(net, batch, True)
    torch.testing.assert_close(loss, candidate, rtol=rtol, atol=atol)
    torch.testing.assert_close(ref, selected, rtol=rtol, atol=atol)
    maximum = 0.
    for k, p in net.named_parameters():
        torch.testing.assert_close(grads[k], p.grad, rtol=rtol, atol=atol, msg=lambda m: k + " " + m)
        maximum = max(maximum, float((grads[k] - p.grad).abs().max()))
    return dict(parameters=len(grads), loss=float(loss), candidate_loss=float(candidate),
                probability_max_abs=float((ref-selected).abs().max()), gradient_max_abs=maximum)


def small_fixture():
    torch.manual_seed(SEED)
    net = Network(np.zeros((8, ink.FEATURES)), 4, width=8).double()
    ids = torch.tensor([[2, 2, 3], [4, 5, 0]])
    addresses = torch.tensor([[1, 1, 2], [3, 4, 0]])
    targets = torch.tensor([[1, 2, 0], [3, 0, 0]])
    draft_pad = torch.tensor([[False, False, False], [False, False, True]])
    mask = torch.tensor([[True, True, True], [False, True, False]])
    batch = ids, addresses, torch.zeros_like(ids), ids == 0, targets, mask, draft_pad
    return verify(net, batch, rtol=1e-11, atol=1e-12)


def audit():
    if OUT.exists():
        raise FileExistsError(OUT)
    peaks = {}
    for mode in ("dense", "active"):
        cmd = [sys.executable, "-m", "scripts.audit_derivative_projection", "--memory", mode]
        peaks[mode] = int(subprocess.check_output(cmd, text=True))
    small = small_fixture()
    net, batch, lengths, ids = material()
    actual = verify(net, batch, rtol=1e-4, atol=3e-6)
    if not np.isclose(actual["loss"], actual["candidate_loss"], rtol=1e-5, atol=1e-5):
        raise ValueError("Combined training loss differs")
    times = {"active": [], "dense": []}
    for i in range(6):
        for mode in (("dense", "active") if i % 2 == 0 else ("active", "dense")):
            start = time.perf_counter()
            step(net, batch, mode == "active")
            times[mode].append(time.perf_counter()-start)
    medians = {k: statistics.median(v) for k, v in times.items()}
    classes = net.generate.out_features
    mask = batch[5]
    sites = {"dense": mask.numel(), "active": int(mask.sum())}
    record = dict(preparation=data.PREPARATION_SHA256, fit=data.manifest()["files"]["fit.jsonl.gz"],
                  implementation={str(p.relative_to(data.ROOT)): data.sha(p) for p in (
                      Path(__file__).resolve(), data.ROOT / "ilm/derivative_mask_writer.py",
                      data.ROOT / "references/derivative_mask_projection_protocol.md")},
                  fit_ids=ids, small=small, batch=actual, sites=sites, word_classes=classes,
                  logit_bytes={k: v*classes*4 for k, v in sites.items()}, rss_bytes=peaks,
                  cpu=sorted(os.sched_getaffinity(0)), times=times, median_seconds=medians,
                  faster=medians["active"] < medians["dense"], full_schedule=schedule(lengths))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: record[k] for k in ("sites", "batch", "rss_bytes", "median_seconds", "full_schedule", "faster")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", choices=["active", "dense"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Select one physical CPU with taskset")
    if args.memory:
        net, batch, _, _ = material()
        step(net, batch, args.memory == "active")
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    else:
        audit()
