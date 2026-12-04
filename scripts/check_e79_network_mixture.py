"""Check the terminal smaller E79 arm against the saved setting A and B networks."""

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts.e79_learner_over_like_text import file_digest, fit_share, interval
from scripts.write_tla_glossary import immutable


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/e79_learner_over_like_text"
ORIGINAL = ROOT / "references/evidence/e66b_like_text"
WORK = ROOT / "artifacts/e66b_like_text"
RUN = ROOT / "artifacts/e79_station/table_24"
TOKENIZER = ROOT / "artifacts/e66_workstation/tok/tokenizer.json"


def read(path):
    return json.loads(path.read_bytes())


def quantify(learner, networks, dev, test, factor):
    step = min(networks, key=lambda k: -np.log2(networks[k]["dev"][dev]).mean())
    chosen = networks[step]
    share = fit_share(learner["dev"][dev], chosen["dev"][dev])
    prob = chosen["test"][test]
    joined = share * learner["test"][test] + (1 - share) * prob
    gain = np.log2(joined / prob)
    return dict(
        network_step=step,
        learner_share=share,
        dev_targets=len(learner["dev"][dev]),
        test_targets=len(prob),
        network_bpc=float(-np.log2(prob).mean() * factor),
        joined_bpc=float(-np.log2(joined).mean() * factor),
        gain_bpc=interval(np.r_[0.0, gain * factor]),
        improved_targets=int((joined > prob).sum()),
    )


def check_setting(setting, partial, tokenizer):
    folder = WORK / ("setting_" + setting)
    manifest = read(folder / "data/manifest.json")
    b = setting == "B"
    evidence = ORIGINAL / (
        "setting_B_plain_completed.json" if b else "setting_A/verification.json"
    )
    public = read(evidence)
    net_hashes = public["evals_sha256"] if b else public["evals_sha256"]["plain"]
    log_pin = (
        public["ordinary_log_sha256"]
        if b
        else file_digest(ORIGINAL / "setting_A/plain.jsonl")
    )
    assert file_digest(folder / "plain/log.jsonl") == log_pin
    networks = {}
    for row in map(json.loads, (folder / "plain/log.jsonl").read_text().splitlines()):
        step = row["step"]
        path = folder / "plain/evals" / f"step_{step:08d}.npz"
        assert file_digest(path) == net_hashes[path.name] and step not in networks
        with np.load(path) as saved:
            networks[step] = {
                s: np.maximum(saved[s].astype(np.float64), 1e-12)
                for s in ("dev", "test")
            }
    assert len(networks) == len(net_hashes) == 25
    point = RUN / "evals" / f"at_{manifest['train_tokens']}.npz"
    with np.load(point) as saved:
        prefix = "" if b else "also_"
        learner = {
            s: np.maximum(
                np.exp2(-saved[prefix + s + "_frozen"][1:].astype(np.float64)), 1e-12
            )
            for s in ("dev", "test")
        }
    assert all(len(learner[s]) == manifest[s + "_tokens"] - 1 for s in learner)
    factor = manifest["test_tokens"] / manifest["test_characters"]
    full = quantify(learner, networks, slice(None), slice(None), factor)
    previous = partial["against_the_network"][setting]["prediction_7"]
    assert full["network_step"] == previous["step"]
    np.testing.assert_allclose(
        [full["learner_share"], full["joined_bpc"], full["network_bpc"]],
        [previous["share_of_the_learner"], previous["joined"], previous["network"]],
        atol=1e-12,
        rtol=0,
    )
    if b:
        trim = public["shared_document_sensitivity"]
        tail, head = trim["dropped_dev_tail"], trim["dropped_test_head"]
    else:
        cut = public["registered_cut"]
        tail, head = cut["dev_tokens"], cut["test_tokens"]
    # Saved prediction zero addresses token one, while the cuts count original tokens.
    dev, test = slice(None, -tail), slice(head - 1, None)
    retained = quantify(learner, networks, dev, test, factor)
    tokens = np.load(folder / "data/test_tokens.npy", allow_pickle=False)
    assert file_digest(TOKENIZER) == manifest["tokenizer_sha256"]
    assert (
        len(tokenizer.decode(tokens.tolist(), skip_special_tokens=False))
        == manifest["test_characters"]
    )
    chars = len(tokenizer.decode(tokens[head:].tolist(), skip_special_tokens=False))
    literal_factor = (len(tokens) - head) / chars
    return dict(
        full=full,
        without_shared_document=retained,
        dev_tail_tokens=tail,
        test_head_tokens=head,
        retained_test_characters=chars,
        network_bpc_literal=retained["network_bpc"] * literal_factor / factor,
        joined_bpc_literal=retained["joined_bpc"] * literal_factor / factor,
        test_chars_factor=factor,
        retained_test_chars_factor=literal_factor,
        learner_array_sha256=file_digest(point),
        network_receipt_sha256=file_digest(evidence),
        network_log_sha256=log_pin,
        manifest_sha256=file_digest(folder / "data/manifest.json"),
    )


if __name__ == "__main__":
    path = PUBLIC / "result_24_only.json"
    partial = read(path)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    result = {s: check_setting(s, partial, tokenizer) for s in ("A", "B")}
    result.update(
        partial_sha256=file_digest(path),
        checker_sha256=file_digest(Path(__file__)),
        tokenizer_sha256=file_digest(TOKENIZER),
    )
    target = PUBLIC / "network_mixture_boundary.json"
    immutable(target, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(file_digest(target))
