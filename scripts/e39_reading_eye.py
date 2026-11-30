"""E39 (references/reading_eye_protocol.md): an eye with nothing to train. A fixed
description of a cell (cumulative-ink frame, stroke directions, local pooling) is
matched to the same description of the canonical cells; context chooses among the
16 nearest signs. Hands and old scripts are learned by storing mean descriptions.

Stages kept on disk: design chosen on development faces, then scoring form by form.
Writes references/evidence/e39_reading_eye/{design.json, result.json}.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
import e19_contextual_reading as e19  # noqa: E402
import e30_font_independent_layer as e30  # noqa: E402
import e33_one_layer as e33  # noqa: E402
from ilm.eye import Eye, nearest  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e39_reading_eye"
ALPHAS, DIRECTIONS, POWERS, SIGMAS, DEV_CHARS, SEED = [0.25, 1.0, 4.0, None], [4, 8], [1.0, 0.5], [1.5, 2.5], 2000, 20261139
BARS = {"held-out print": 0.10, "handwriting": 0.50, "historic": 1.0}


def choose_design(cells, has, canonical):
    """The setting that reads most characters of the development faces from canonical prototypes alone."""
    kept = EVID / "design.json"
    if kept.exists():
        return json.loads(kept.read_text())
    faces = [n for n, v in e30.FACES.items() if v[2] == "train" and n != "Noto Sans Regular"]
    rng = np.random.default_rng(SEED)
    picks = {n: np.sort(rng.choice(np.flatnonzero(has[n]), DEV_CHARS, replace=False)) for n in faces}
    table = []
    for alpha, d, p, s in itertools.product(ALPHAS, DIRECTIONS, POWERS, SIGMAS):
        eye = Eye(alpha=alpha, directions=d, power=p, sigma=s)
        protos = eye.describe(canonical)
        acc = {n: float(((eye.describe(cells[n][picks[n]]) @ protos.T).argmax(1).numpy() == picks[n]).mean()) for n in faces}
        table.append(dict(alpha=alpha, directions=d, power=p, sigma=s, mean=float(np.mean(list(acc.values()))), faces=acc))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in table[-1].items() if k != "faces"}), flush=True)
    best = max(table, key=lambda r: r["mean"])
    raw = {n: float(((F.normalize(torch.from_numpy(cells[n][picks[n]]).float().flatten(1), dim=-1) @ F.normalize(torch.from_numpy(canonical).float().flatten(1), dim=-1).T).argmax(1).numpy() == picks[n]).mean()) for n in faces}
    design = dict(chosen={k: best[k] for k in ("alpha", "directions", "power", "sigma")}, development_faces=faces, characters_per_face=DEV_CHARS,
                  development_mean=best["mean"], development_by_face=best["faces"], raw_pixels_by_face=raw, raw_pixels_mean=float(np.mean(list(raw.values()))), table=table)
    kept.write_text(json.dumps(design, indent=1) + "\n")
    return design


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    canonical = np.load(Z / "glyphs.npy")
    cells, has = e30.render_faces(omega, canonical)
    design = choose_design(cells, has, canonical)
    print(json.dumps(dict(chosen=design["chosen"], development_mean=design["development_mean"], raw_pixels_mean=design["raw_pixels_mean"])), flush=True)
    eye = Eye(**design["chosen"])
    c0 = time.process_time()
    protos = eye.describe(canonical)
    describe_cpu = time.process_time() - c0
    hc, hl, hr = e33.handwriting()
    tc, tl, te, tr = e33.historic(omega)
    # one memory for every kind of writing: the canonical cell of each sign, and one mean description per sign per kind it was shown in
    c0 = time.process_time()
    extra, extra_label, shown = [], [], {}
    groups = [("handwriting", hc[hr == e33.TRAIN], hl[hr == e33.TRAIN].astype(np.int64))] + [
        (era, tc[(te == e) & (tr == e33.TRAIN)], tl[(te == e) & (tr == e33.TRAIN)].astype(np.int64)) for e, era in enumerate(ERAS)]
    for name, imgs, lab in groups:
        feats = eye.describe(imgs)
        order = np.argsort(lab, kind="stable")
        cut = np.flatnonzero(np.r_[True, lab[order][1:] != lab[order][:-1]])
        sums = torch.from_numpy(np.add.reduceat(feats.numpy()[order], cut, axis=0))
        extra.append(F.normalize(sums, dim=-1))
        extra_label.append(lab[order][cut])
        shown[name] = dict(training_images=int(len(lab)), signs=int(len(cut)))
    memory = torch.cat([protos] + extra)
    memory_label = np.concatenate([np.arange(n)] + extra_label)
    examples_cpu = time.process_time() - c0
    raw_protos = F.normalize(torch.from_numpy(canonical).float().flatten(1), dim=-1)

    train_stream, test, dev = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "test", "dev"))
    dev = dev[: e33.DEV_WINDOWS * e33.CTX + 1]
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n, par)
    modern = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y = test[1:]

    forms = {}  # the forms, pages and seeds of E33
    for name, (_, _, role) in e30.FACES.items():
        if role.startswith("held-out"):
            ids = np.flatnonzero(has[name])
            forms[name] = (role, cells[name][ids], ids, cells[name][ids], ids)
    forms["handwriting"] = ("handwriting", hc[hr == e33.TEST], hl[hr == e33.TEST].astype(np.int64), hc[hr == e33.DEV], hl[hr == e33.DEV].astype(np.int64))
    for e, era in enumerate(ERAS):
        a, b = (te == e) & (tr == e33.TEST), (te == e) & (tr == e33.DEV)
        forms[era] = ("historic", tc[a], tl[a].astype(np.int64), tc[b], tl[b].astype(np.int64))

    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(
        protocol="references/reading_eye_protocol.md", design=design["chosen"], trained_weights=0, description_length=int(protos.shape[1]),
        describe_canonical_cpu_seconds=round(describe_cpu, 1), store_examples_cpu_seconds=round(examples_cpu, 1), stored=shown,
        prototypes=dict(canonical=n, examples=int(len(memory_label) - n), bytes_as_float16=int(memory.numel() * 2)), forms={})
    for f, (name, (kind, ti, tl_, di, dl_)) in enumerate(forms.items()):
        if name in res["forms"]:
            continue
        t0 = time.time()
        inst = e33.lay_out(test, tl_, n, e33.SEED + 10 * f)
        inst[0] = -1
        shown_t = inst[1:] >= 0
        dinst = e33.lay_out(dev, dl_, n, e33.SEED + 10 * f + 1)
        dinst[0] = -1
        dshown = dinst[1:] >= 0
        row = dict(kind=kind, test_images=int(len(ti)), characters=int(len(np.unique(tl_))), share_of_test_tokens_in_form=float(shown_t.mean()), readers={})

        def scored(h):
            bits = e14.apply(canon.features(mem, h, test), par, n)
            return dict(tokens_recognised=float((h[1:] == y)[shown_t].mean()), page_tokens_recognised=float((h[1:] == y).mean()), bits=float(bits.mean()),
                        minus_canonical=boot(bits - modern[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))

        def alone(cand):
            return np.where(inst >= 0, cand[np.maximum(inst, 0), 0], test)

        def with_context(cand, sim, dcand, dsim):
            best = None
            for beta in e19.BETAS:
                h = e33.read_tokens(base, dev, dinst, dcand, dsim, beta)
                acc = float((h[1:] == dev[1:])[dshown].mean()) if dshown.any() else 0.0
                best = (acc, beta) if best is None or acc > best[0] else best
            return dict(beta=best[1], development_tokens_recognised=best[0], **scored(e33.read_tokens(base, test, inst, cand, sim, best[1])))

        cand, _ = nearest(F.normalize(torch.from_numpy(ti).float().flatten(1), dim=-1), raw_protos)
        row["readers"]["raw_pixels"] = dict(images_recognised=float((cand[:, 0] == tl_).mean()), **scored(alone(cand)))
        q, dq = eye.describe(ti), eye.describe(di)
        cand, sim = nearest(q, protos)
        row["readers"]["eye"] = dict(images_recognised=float((cand[:, 0] == tl_).mean()), right_sign_among_candidates=float((cand == tl_[:, None]).any(1).mean()), **scored(alone(cand)))
        if kind != "historic":  # print alone is not expected to read an old script; that number is reported without the cost of a context pass
            row["readers"]["eye_with_context"] = with_context(cand, sim, *nearest(dq, protos))
        if kind in ("handwriting", "historic"):
            cand, sim = nearest(q, memory, labels=memory_label)
            row["readers"]["eye_examples"] = dict(images_recognised=float((cand[:, 0] == tl_).mean()), right_sign_among_candidates=float((cand == tl_[:, None]).any(1).mean()), **scored(alone(cand)))
            row["readers"]["eye_examples_with_context"] = with_context(cand, sim, *nearest(dq, memory, labels=memory_label))
            np.save(EVID / f"read_{name.replace(' ', '_')}.npy", e33.read_tokens(base, test, inst, cand, sim, row["readers"]["eye_examples_with_context"]["beta"]).astype(np.int32))
        final = row["readers"].get("eye_examples_with_context") or row["readers"].get("eye_with_context")
        row["bar_bits"] = BARS.get(kind)
        row["within_bar"] = None if row["bar_bits"] is None or final is None else bool(final["minus_canonical"]["mean"] <= row["bar_bits"])
        row["seconds"] = round(time.time() - t0)
        res["forms"][name] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(name, json.dumps({k: ({a: ({x: (round(z, 4) if isinstance(z, float) else z) for x, z in b.items() if x != "minus_canonical"} | {"above": round(b["minus_canonical"]["mean"], 3)}) for a, b in v.items()} if k == "readers" else v) for k, v in row.items()}), flush=True)
    F_ = res["forms"]
    serif, display, hand = F_["Noto Serif Regular"], F_["ZCOOL QingKe HuangYou"], F_["handwriting"]
    res["decisions"] = dict(
        eye_replaces_trained_layer_for_print=bool(serif["readers"]["eye"]["tokens_recognised"] >= 0.925 and serif["within_bar"]),
        reads_an_unseen_style_the_trained_layer_could_not=bool(display["readers"]["eye"]["images_recognised"] > 0.347),
        learns_a_hand_without_gradient_steps=bool(hand["within_bar"]),
        reads_half_of_handwriting_from_print_alone=bool(hand["readers"]["eye"]["images_recognised"] >= 0.5),
        historic_stages_within_one_bit={era: bool(F_[era]["within_bar"]) for era in ERAS})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
