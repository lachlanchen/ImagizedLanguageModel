"""Measure the reference under correct and self-written histories, keeping separators equal."""

from zipfile import ZipFile
import numpy as np
import torch
from scripts.evaluate_causal_book_words import ARCHIVE, FRESH, Feedback, load_table
from scripts.evaluate_passage_selector import read_ink
from scripts.train_causal_book_words import extended_bank, configure_cuda_cli, gpu_owner
from scripts.prepare_causal_book_words import PUB, old
from ilm.visual_lm.causal_book_words import CausalBookWriter


def logprob(net, bank, s, m, y, task):
    values = []
    for j in range(0, len(y), 128):
        src, marks, labels, mode = [
            torch.as_tensor(x[j : j + 128], device="cuda").long()
            for x in (s, m, y, task)
        ]
        q, a, g = net.observe(bank, src, marks, mode)
        spell = net.spell_logprob(q, bank.codes[labels], bank.lengths[labels])
        copy = (a * src.eq(labels[:, None])).sum(1) * g
        values.extend(torch.logaddexp(copy.log(), torch.log1p(-g) + spell).tolist())
    return np.array(values)


@torch.inference_mode()
def main():
    configure_cuda_cli()
    out = {}
    with gpu_owner(), ZipFile(ARCHIVE) as z:
        net = CausalBookWriter("dense", "cuda").net
        bank = extended_bank("cuda")
        fb = Feedback(bank)
        face = bank.face
        for split in FRESH:
            tab = load_table(split)
            raw = tab["source"].copy()
            teacher = raw.copy()
            marks = tab["marks"].copy()
            prior_ok = np.ones(len(raw), bool)
            result = {}
            for j in range(3):
                emitted = read_ink(z, split + f"/dense/word{j+1}")
                legal = np.array([len(w) > 0 for w in emitted])
                eligible = (tab["task"] == 0) & ~tab["ends"][:, :j].any(1)
                if j == 0:
                    eligible = np.ones(len(raw), bool)
                ix = np.flatnonzero(legal & eligible)
                seq = [tuple(face.address[bytes(cell)] for cell in w) for w in emitted]
                w = fb.addresses(seq)
                y = tab["target"][:, j]
                args = (marks[ix], y[ix], tab["task"][ix])
                truth = logprob(net, bank, teacher[ix], *args)
                own = logprob(net, bank, raw[ix], *args)
                actual = logprob(net, bank, raw[ix], marks[ix], w[ix], tab["task"][ix])
                misses = y[ix] != w[ix]
                wrong_history = ~prior_ok[ix]
                gap = truth - own
                result[str(j + 1)] = dict(
                    active_eligible=len(ix),
                    misses=int(misses.sum()),
                    published_below_emitted=int((misses & (own < actual - 1e-4)).sum()),
                    published_above_emitted=int((misses & (own > actual + 1e-4)).sum()),
                    wrong_history=int(wrong_history.sum()),
                    mean_published_nll_supplied=float(-truth.mean()),
                    mean_published_nll_self=float(-own.mean()),
                    mean_nll_penalty_after_wrong=float(gap[wrong_history].mean())
                    if wrong_history.any()
                    else None,
                    max_drift_correct_histories=float(np.abs(gap[~wrong_history]).max())
                    if (~wrong_history).any()
                    else None,
                )
                prior_ok &= y == w
                raw = np.column_stack((raw[:, 1:], w))
                teacher = np.column_stack((teacher[:, 1:], y))
                marks = np.column_stack((marks[:, 1:], np.zeros(len(raw), np.int64)))
            out[split] = result
    old.base.dump(
        PUB / "histories.json", dict(archive=old.base.sha(ARCHIVE), steps=out)
    )
    print(out, flush=True)


if __name__ == "__main__":
    main()
