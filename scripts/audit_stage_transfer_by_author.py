"""Check language transfer on all eligible independently written contrast frames."""

from collections import Counter, defaultdict
from itertools import permutations
import json
from ilm.visual_lm.modifier_reader import ModifierReader
from ilm.visual_lm.pictured_cues import PicturedCues
from scripts.author_shared_stage_requests import NAMES, OUT
from scripts.score_shared_stage_reader import read, group
from scripts.train_page_inventory import MODEL as WRITER, pixels, write_json
from scripts.train_pictured_modifiers import MODEL
from scripts.train_shared_stage_reader import DEST
from scripts.train_sourced_history import STAGES


def main():
    path = OUT / "independent_scores.json"
    if path.exists():
        raise FileExistsError(path)
    primary = read(OUT / "predictions.json")["scores"]
    panels = read(OUT / "panel.json")
    primary_q = {q for pair in panels["pairs"] for _, q in pair["members"]} | {
        r["question"] for r in panels["histories"]
    }
    models = {
        "fragment": PicturedCues(WRITER / "pictured_cues.npz"),
        "ordered": ModifierReader.load(MODEL / "ordered.npz"),
    }
    for variant in ("canonical-stage", "shared-stage"):
        models[variant] = ModifierReader.load(DEST / (variant + ".npz"))
    excluded = read(OUT / "review.json")["secondary_excluded_history"]
    outcomes = {}
    summary = defaultdict(Counter)
    errors = defaultdict(Counter)
    overlap = defaultdict(set)
    for lang, names in NAMES.items():
        panel = json.loads(
            read(OUT / "authors" / f"independent-{lang}.json")["content"]
        )
        for field, frames in panel.items():
            for n, frame in enumerate(frames):
                if field == "history" and n in excluded[lang]:
                    continue
                queries = []
                if field == "history":
                    queries = [(frame, group(lang, "full"), None)]
                else:
                    assert all(frame.count(name) == 1 for name in names[:2])
                    template = frame.replace(names[0], "{target}").replace(
                        names[1], "{other}"
                    )
                    for i, j in permutations(range(3), 2):
                        queries.append(
                            (
                                template.format(target=names[i], other=names[j]),
                                group(lang, STAGES[i]),
                                group(lang, STAGES[j]),
                            )
                        )
                rows = []
                for q, target, other in queries:
                    cells = pixels(q)
                    pred = {
                        name: model.locate(cells)[0] for name, model in models.items()
                    }
                    if q in primary:
                        assert all(v == primary[q][k][0] for k, v in pred.items())
                    if q in primary_q:
                        overlap[lang].add(q)
                    for name, ix in pred.items():
                        kind = "history" if other is None else "selection"
                        k = f"{name}/{lang}/{kind}"
                        if ix == target:
                            answer = "correct"
                        elif ix == other:
                            answer = "excluded"
                        elif ix // 6 != target // 6:
                            answer = "other language"
                        elif ix % 6 < 3:
                            answer = "history action"
                        else:
                            answer = "other stage"
                        errors[k][answer] += 1
                    rows.append(
                        dict(
                            question=q,
                            wanted=target,
                            excluded=other,
                            predicted=pred,
                            primary=q in primary_q,
                        )
                    )
                outcomes[f"{lang}/{field}/{n}"] = rows
                for name in models:
                    k = f"{name}/{lang}/" + (
                        "history" if field == "history" else "selection"
                    )
                    summary[k].update(
                        n=1,
                        complete=int(
                            all(r["predicted"][name] == r["wanted"] for r in rows)
                        ),
                    )
    write_json(
        path,
        dict(
            frames=summary,
            decisions=errors,
            primary_overlap={k: len(v) for k, v in overlap.items()},
            outputs=outcomes,
        ),
    )


if __name__ == "__main__":
    main()
