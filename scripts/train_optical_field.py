"""Fit matched short and long optical fields against a fixed suffix law."""

import json
from time import monotonic
import numpy as np
import torch
from safetensors.torch import save_file

from ilm.visual_lm.optical_field import (
    Alphabet,
    LocalLaw,
    Residual,
    field_features,
    histories,
    last_features,
    text_ids,
    ORDER,
)
from scripts.prepare_optical_field import EVID, MODEL, WORK, SEED, put, sha
from scripts.train_span_choice import gpu_owner
from scripts.verse_gpu_runtime import configure_cuda_cli


def fit(arm, books, alphabet, law):
    horizon = 256 if arm == "long" else ORDER
    torch.manual_seed(SEED)
    model = Residual(alphabet).cuda()
    initial = sha(
        b"".join(v.cpu().numpy().tobytes() for v in model.state_dict().values())
    )
    optimize = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    feats, prior, labels = [], [], []
    for seq in books:
        f = field_features(seq, alphabet, horizon)
        t = 390
        check = last_features(seq[t - 255 : t + 1][None], alphabet, horizon)[0]
        assert np.allclose(check, f[t], atol=1e-5)
        feats.append(
            torch.tensor(f[ORDER - 1 : -1], device="cuda", dtype=torch.float16)
        )
        prior.append(torch.tensor(law.lookup(histories(seq)), device="cuda"))
        labels.append(torch.tensor(seq[ORDER:], device="cuda"))
    x, ids, y = map(torch.cat, (feats, prior, labels))
    del feats, prior, labels
    lp = torch.from_numpy(law.logp).cuda()
    rng = np.random.default_rng(SEED)
    epochs = []
    for rate in (0.001, 0.0006, 0.0003):
        optimize.param_groups[0]["lr"] = rate
        indices = rng.permutation(len(y)).astype(np.int32)
        losses = torch.zeros((), device="cuda")
        for ix in torch.from_numpy(indices).cuda().split(2048):
            logits = model(x[ix].float(), lp[ids[ix]])
            loss = torch.nn.functional.cross_entropy(logits, y[ix])
            optimize.zero_grad(set_to_none=True)
            loss.backward()
            optimize.step()
            losses += loss.detach() * len(ix)
        epochs.append(
            {
                "rate": rate,
                "schedule_sha256": sha(indices.tobytes()),
                "mean_nll": losses.item() / len(y),
            }
        )
        print(arm, epochs[-1], flush=True)
    torch.cuda.synchronize()
    seconds = monotonic() - start
    memory = torch.cuda.max_memory_allocated()
    assert seconds < 600 and memory < 12 * 2**30
    path = MODEL / (arm + ".safetensors")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(path),
    )
    return {
        "seconds": seconds,
        "peak_bytes": memory,
        "events_per_pass": len(y),
        "epochs": epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights": sha(path.read_bytes()),
        "initial": initial,
    }


def main():
    configure_cuda_cli()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    MODEL.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((EVID / "books.json").read_text())
    raw = (WORK / "training.json").read_bytes()
    assert sha(raw) == manifest["files"]["training.json"]
    if (EVID / "fit.json").exists():
        raise RuntimeError("Complete fit receipt exists")
    alphabet = Alphabet.supplied()
    np.save(MODEL / "ink.npy", alphabet.cells)
    lut = alphabet.text_table()
    books = [text_ids(s, lut) for s in json.loads(raw)]
    start = monotonic()
    counts = LocalLaw.fit(books[:64], len(alphabet.cells), MODEL / "counts.npz")
    shared_seconds = monotonic() - start
    start = monotonic()
    LocalLaw.fit(books, len(alphabet.cells), MODEL / "all_counts.npz")
    all_seconds = monotonic() - start
    print("count seconds", shared_seconds, all_seconds, flush=True)
    with gpu_owner():
        runs = {
            arm: fit(arm, books[64:], alphabet, counts) for arm in ("short", "long")
        }
    assert runs["short"]["initial"] == runs["long"]["initial"]
    assert [x["schedule_sha256"] for x in runs["short"]["epochs"]] == [
        x["schedule_sha256"] for x in runs["long"]["epochs"]
    ]
    put(
        EVID / "fit.json",
        {
            "arms": runs,
            "count_seconds": [shared_seconds, all_seconds],
            "files": {
                p.name: {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
                for p in sorted(MODEL.iterdir())
                if p.suffix in (".npz", ".npy", ".safetensors")
            },
            "alphabet": len(alphabet.cells),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
    )


if __name__ == "__main__":
    main()
