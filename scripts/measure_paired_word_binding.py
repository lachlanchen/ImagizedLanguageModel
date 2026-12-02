"""Measure source-word binding in the two released optical dictionary writers."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from ilm.visual_lm.grounded_ink import MODEL, load_writer, render_answer
from ilm.visual_lm.natural_reason import picture, read_runs, row_picture
from scripts.fit_grounded_ink_writer import load_training

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/paired_word_binding"
PROOF = ROOT / "formal/ilm_theory/IlmTheory/Binding.lean"
PLAN = ROOT / "references/paired_optical_likelihood_protocol.md"


def make_pair(row):
    """Pick exclusive witnesses by their occurrence in each reviewed clause."""
    body = {i for i, region in enumerate(row["regions"]) if region == 2}
    fixed = {w for i, w in enumerate(row["src"]) if i not in body}
    spans = [{i for i in body if mask[i]} for mask in row["witnesses"]]
    groups = row["groups"]
    chosen = []
    for g, span in enumerate(spans):
        for word in groups[g]:
            if len(word) < 4 * 1024 or word in fixed or word in groups[1-g]:
                continue
            addresses = {i for i in body if row["src"][i] == word}
            if addresses and addresses <= span - spans[1-g]:
                chosen.append(word)
                break
        else:
            return None
    a, b = chosen
    swap = {a: b, b: a}
    changed = dict(row, src=[swap.get(w, w) if i in body else w
                             for i, w in enumerate(row["src"])],
                   groups=[[swap.get(w, w) for w in words] for words in groups])
    return [row, changed], chosen


def binding_cost(l00, l01, l10, l11):
    """Conditional two-answer log loss averaged across the original and twin."""
    return float((np.logaddexp(0, l01 - l00) + np.logaddexp(0, l10 - l11)) /
                 (2 * math.log(2)))


def total_logp(model, page, answer):
    row = dict(page, groups=answer, witnesses=None)
    loss, details = model.loss([row])
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite optical likelihood")
    positions = sum(map(len, answer)) + len(answer)  # breaks plus final stop
    if positions != details["positions"]:
        raise ValueError("Mismatch in complete answer positions")
    return -float(loss) * positions


def images_for(row):
    head, body, question = [
        [w for w, region in zip(row["src"], row["regions"], strict=True) if region == r]
        for r in (1, 2, 3)
    ]
    page = row_picture([head, *read_runs(picture(body))])
    question_image = picture(question)
    if sum(read_runs(page), []) != head + body or sum(read_runs(question_image), []) != question:
        raise ValueError("Changed pictured source during layout")
    return page, question_image


def png(archive, path, image):
    data = BytesIO()
    image.save(data, format="PNG", compress_level=6)
    blob = data.getvalue()
    archive.writestr(path, blob)
    return sha256(blob).hexdigest()


def evaluate(model, rows, pair, name, arm, archive):
    logs = [[total_logp(model, page, target["groups"]) for target in rows] for page in rows]
    (l00, l01), (l10, l11) = logs
    cost = binding_cost(l00, l01, l10, l11)
    blind = binding_cost(l00, l01, l00, l01)
    if blind < 1 - 1e-10:
        raise ArithmeticError("A source-blind control beat its one-bit lower bound")
    free = []
    for side, row in enumerate(rows):
        page, question = images_for(row)
        groups, trace = model.answer(page, question)
        expected = pair if side == 0 else pair[::-1]
        structured = len(groups) == 2 and all(groups) and trace["stopped"]
        bound = bool(structured and all(w in groups[i] and w not in groups[1-i]
                                        for i, w in enumerate(expected)))
        prefix = f"{name}/{arm}/{side}"
        free.append(dict(two_groups_and_stop=bool(structured), bound=bound,
                         exact=bool(trace["stopped"] and groups == row["groups"]),
                         stop=trace["stopped"], steps=trace["steps"], words=list(map(len, groups)),
                         answer_sha256=png(archive, prefix + "-answer.png", render_answer(groups))))
        if arm == "ordinary":
            png(archive, f"{name}/{side}-page.png", page)
            png(archive, f"{name}/{side}-target.png", render_answer(row["groups"]))
    return dict(log_probabilities=logs, bits=cost, source_blind_bits=blind,
                both_strict=l00 > l01 and l11 > l10, outputs=free)


@torch.inference_mode()
def run(out):
    dest = out / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    cases = [r for r in load_training() if r["id"].startswith("dictionary/")]
    if len(cases) != 46:
        raise ValueError("Actual dictionary cohort differs from registration")
    models = {arm: load_writer(arm) for arm in ("ordinary", "witnessed")}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as td:
        scratch = Path(td)
        detail = []
        with ZipFile(scratch / "outputs.zip", "w", compression=ZIP_STORED) as archive:
            for row in cases:
                sample = make_pair(row)
                if sample is None:
                    detail.append(dict(id=row["id"], eligible=False))
                    continue
                twins, words = sample
                item = dict(id=row["id"], eligible=True, witnesses=[sha256(w).hexdigest() for w in words])
                for arm, model in models.items():
                    item[arm] = evaluate(model, twins, words, row["id"], arm, archive)
                detail.append(item)
        selected = [r for r in detail if r["eligible"]]
        if not selected:
            raise ValueError("No eligible pairs")
        stats = {}
        for arm in models:
            scores = [r[arm] for r in selected]
            stats[arm] = dict(mean_bits=float(np.mean([r["bits"] for r in scores])),
                              mean_source_blind_bits=float(np.mean([r["source_blind_bits"] for r in scores])),
                              both_prefer=sum(r["both_strict"] for r in scores),
                              below_half_bit=sum(r["bits"] < .5 for r in scores),
                              free_both_bind=sum(all(o["bound"] for o in r["outputs"]) for r in scores),
                              free_both_exact=sum(all(o["exact"] for o in r["outputs"]) for r in scores),
                              free_structure=sum(o["two_groups_and_stop"] for r in scores for o in r["outputs"]))
        files = [PLAN, PROOF, *[MODEL / (arm + ".safetensors") for arm in models]]
        rec = dict(registered_pages=len(cases), eligible=len(selected), ineligible=len(cases)-len(selected),
                   inputs={str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files},
                   raw_archive_sha256=sha256((scratch / "outputs.zip").read_bytes()).hexdigest(),
                   summary=stats, pages=detail)
        (scratch / "result.json").write_text(json.dumps(rec, indent=2, allow_nan=False)+"\n")
        for filename in ("outputs.zip", "result.json"):
            (scratch / filename).replace(out / filename)
        print(json.dumps(dict(eligible=len(selected), **stats), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PUBLIC)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.out)
