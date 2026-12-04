"""Check the tied prototype identity on terminal weights and its SGD rule by autodiff."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from ilm.visual_lm.word_run_translation import WordRunTranslator
from scripts.audit_word_translation_training import ARMS, MODEL, OUT, bound, check, save


def main():
    torch.set_num_threads(1)
    seal = "0477e2cb434c05a9dae0bbc40ced24d7644182aaacf828e65ded95d19a5b8141"
    bound(MODEL / "comparison.json", seal)
    fitted = json.loads((MODEL / "comparison.json").read_bytes())
    nets = {}
    for name, root in ARMS.items():
        bound(root / "fit.json", fitted["fit_sha256"][name])
        for f, h in json.loads((root / "fit.json").read_bytes())["files"].items():
            bound(root / f, h)
        nets[name] = WordRunTranslator.load(root).model
    with torch.no_grad():
        net = nets["genuine"]
        F = net.spelling
        Q = nets["permuted"].spelling
        H = net.prototypes()
        q = net.spell(Q)
        corrected = H - q
        restored = corrected + q
        check(
            torch.equal(H, net.prototype + net.spell(F)), "Terminal tied table differs"
        )
        actual = dict(
            feature_shape=list(F.shape),
            prototype_shape=list(H.shape),
            linear_weight_shape=list(net.spell.weight.shape),
            linear_bias=net.spell.bias is not None,
            eos_feature_zero=bool((F[0] == 0).all()),
            same_non_eos_rows=int((F[1:] == Q[1:]).all(1).sum()),
            fp32_reassignment_max_abs=float((H - restored).abs().max()),
        )
        check(
            actual["fp32_reassignment_max_abs"] < 1e-5
            and actual["same_non_eos_rows"] == 0
            and not actual["linear_bias"],
            "Terminal reassignment failed",
        )
    # Both indexed prototype inputs and the full tied output contribute to G.
    g = torch.Generator().manual_seed(1739)

    def rand(*shape):
        return torch.randn(shape, generator=g, dtype=torch.float64)

    features = rand(7, 5)
    residual = rand(7, 3).requires_grad_()
    projection = rand(5, 3).requires_grad_()
    old = residual + features @ projection
    old.retain_grad()
    ids = torch.tensor([0, 2, 2, 4])
    hidden = (old[ids] + rand(4, 3)).tanh()
    loss = torch.nn.functional.cross_entropy(hidden @ old.T, torch.tensor([5, 0, 1, 3]))
    loss.backward()
    G = old.grad
    eta = 0.03125
    step = (residual - eta * residual.grad) + features @ (
        projection - eta * projection.grad
    )
    gram = torch.eye(7, dtype=torch.float64) + features @ features.T
    toy = dict(
        seed=1739,
        shape=[7, 5, 3],
        eta=eta,
        residual_derivative_max_abs=float((residual.grad - G).abs().max()),
        projection_derivative_max_abs=float(
            (projection.grad - features.T @ G).abs().max()
        ),
        effective_step_max_abs=float(
            (step.detach() - old.detach() + eta * gram @ G).abs().max()
        ),
    )
    check(
        max(toy[k] for k in toy if k.endswith("_abs")) < 1e-12,
        "Toy SGD reconstruction failed",
    )
    root = OUT.parent / "word_prototype"
    save(
        root / "verification.json",
        dict(
            comparison_sha256=seal,
            implementation_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            actual=actual,
            synthetic=toy,
        ),
    )
    print(json.dumps(dict(actual=actual, synthetic=toy)), flush=True)


if __name__ == "__main__":
    main()
