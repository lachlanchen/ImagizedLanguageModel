"""Fit matched canonical and candidate-relative optical readers on the registered requests."""
from collections import Counter
from functools import lru_cache
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from ilm.visual_lm.modifier_reader import ModifierReader, ink_ids
from ilm.visual_lm.stage_reader import StageReader
from scripts.author_shared_stage_requests import OUT
from scripts.train_pictured_modifiers import MODEL, requests
from scripts.train_page_inventory import ROOT, pixels, sha, write_json

DEST = ROOT / "models/shared_stage"


def objective(theta, model, views, wanted, weight):
    nrows = 8 if model.mode == "shared-stage" else 12
    matrix = theta.reshape(nrows, -1)
    coef, bias = matrix[:, :-1], matrix[:, -1]
    scores = model.logits(views, coef, bias)
    normalizer = logsumexp(scores, axis=1)
    loss = weight @ (normalizer - scores[np.arange(len(wanted)), wanted])
    residual = np.exp(scores - normalizer[:, None])
    residual[np.arange(len(wanted)), wanted] -= 1.0
    residual *= weight[:, None]
    if model.mode == "shared-stage":
        history = residual[:, model.history]
        dw = np.zeros_like(coef)
        db = np.zeros_like(bias)
        dw[:6] = (views[0].T @ history).T
        db[:6] = history.sum(0)
        for i, mat in enumerate(views[1:]):
            selected = residual[:, [3+i, 9+i]]
            dw[6:] += (mat.T @ selected).T
            db[6:] += selected.sum(0)
    else:
        dw = (views[0].T @ residual).T
        db = residual.sum(0)
    penalty = 1 / (5 * len(wanted))
    loss += 0.5 * penalty * np.vdot(coef, coef)
    return loss, np.column_stack([dw + penalty * coef, db]).ravel()


def main():
    path = OUT / "fit.json"
    if path.exists():
        raise FileExistsError(path)
    DEST.mkdir(exist_ok=True)
    qs = requests()
    @lru_cache(None)
    def glyph(c):
        return ink_ids(pixels(c))[0]
    ids = [tuple(map(glyph, q)) for q in qs]
    old = ModifierReader.load(MODEL / "ordered.npz")
    labels = np.array(list(qs.values()))
    freq = Counter(labels)
    weights = np.array([1 / (len(freq) * freq[k]) for k in labels])
    fits = {}
    for mode, nrows in (("canonical-stage", 12), ("shared-stage", 8)):
        start = time.monotonic()
        model = StageReader(old.anchors, mode)
        data = model.views([model.segment(x) for x in ids])
        theta = np.zeros(nrows * (model.dimensions + 1))
        args = (model, data, labels, weights)
        # Test the analytic derivative at a nonuniform distribution along its steepest direction.
        _, grad = objective(theta, *args)
        probe = theta - grad
        _, grad = objective(probe, *args)
        direction = grad / np.linalg.norm(grad)
        step = 1e-5 * direction
        rough = (objective(probe + step, *args)[0] - objective(probe - step, *args)[0]) / 2e-5
        err = abs(rough - grad @ direction)
        assert err < 1e-7, err
        fit = minimize(objective, theta, args=args, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=500, gtol=1e-7, ftol=1e-12))
        if not fit.success:
            raise RuntimeError(fit.message)
        matrix = fit.x.reshape(nrows, -1)
        model.coef, model.bias = matrix[:, :-1].astype(np.float32), matrix[:, -1].astype(np.float32)
        filename = DEST / (mode + ".npz")
        model.save(filename)
        scores = model.logits(data, model.coef, model.bias)
        restored = ModifierReader.load(filename)
        for i in range(0, len(qs), 331):
            pred, check = restored.locate(pixels(list(qs)[i]))
            np.testing.assert_allclose(check, scores[i], atol=1e-6)
        fits[mode] = dict(parameters=matrix.size, seconds=time.monotonic()-start, iterations=fit.nit,
                          objective=fit.fun, training_correct=int((scores.argmax(1)==labels).sum()),
                          gradient_error=err, sha256=sha(filename), bytes=filename.stat().st_size)
        print(mode, fits[mode], flush=True)
    write_json(path, dict(questions=len(qs), bank=sha(ROOT/"references/evidence/pictured_modifiers_v1/fit.json"),
                          source={p: sha(ROOT/p) for p in ("ilm/visual_lm/stage_reader.py", "scripts/train_shared_stage_reader.py")}, arms=fits))


if __name__ == "__main__":
    main()
