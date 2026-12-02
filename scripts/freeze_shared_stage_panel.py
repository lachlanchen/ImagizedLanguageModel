"""Freeze semantically reviewed, independently authored questions before model scoring."""

from functools import lru_cache
from itertools import combinations
import json

from ilm.visual_lm.modifier_reader import ink_ids
from scripts.author_pictured_modifiers import OUT as OLD
from scripts.author_shared_stage_requests import NAMES, OUT, MODEL
from scripts.train_page_inventory import pixels, sha, write_json
from scripts.train_pictured_modifiers import requests
from scripts.train_sourced_history import STAGES


def main():
    final = OUT / "panel.json"
    if final.exists():
        raise FileExistsError(final)
    review = json.loads((OUT / "review.json").read_text())
    old = set(json.loads((OLD / "routes.json").read_text())) | set(requests())

    @lru_cache(None)
    def glyph(c):
        return ink_ids(pixels(c))[0]

    used = {tuple(map(glyph, q)) for q in old}

    def reserve(q):
        key = tuple(map(glyph, q))
        if key in used:
            raise ValueError(f"Duplicate pictured question: {q}")
        used.add(key)

    result = dict(
        primary_author=MODEL,
        additional_authors=["qwen3:30b-a3b-instruct-2507-q4_K_M","Codex independent question author"],
        review=sha(OUT / "review.json"),
        sources={},
        pairs=[],
        histories=[],
    )
    for lang, names in NAMES.items():
        for task, n in (("wanted_first", 3), ("wanted_last", 3), ("history", 4)):
            chosen = review["selected"][lang][task]
            if len(chosen) != n:
                raise ValueError((lang, task, len(chosen)))
            for slot, (filename, field, index) in enumerate(chosen):
                raw = OUT / "authors" / filename
                record = json.loads(raw.read_text())
                source = json.loads(record["content"])
                result["sources"][filename] = sha(raw)
                q = source[field][index]
                if isinstance(q, dict) and len(q) == 1:
                    q = next(iter(q.values()))
                if not isinstance(q, str):
                    raise ValueError((filename, field, index))
                if task == "history":
                    assert sum(k in q for k in names) >= 2
                    reserve(q)
                    result["histories"].append(dict(lang=lang, question=q))
                    continue
                assert q.count(names[0]) == q.count(names[1]) == 1 and names[2] not in q
                assert (q.index(names[0]) < q.index(names[1])) == (
                    task == "wanted_first"
                )
                template = q.replace(names[0], "{wanted}").replace(names[1], "{other}")
                for a, b in combinations(range(3), 2):
                    members = []
                    for i, j in [(a, b), (b, a)]:
                        full = template.format(wanted=names[i], other=names[j])
                        reserve(full)
                        members.append([STAGES[i], full])
                    result["pairs"].append(
                        dict(
                            lang=lang,
                            kind="stage",
                            frame=task + "-" + str(slot + 1),
                            members=members,
                        )
                    )
    write_json(final, result)


if __name__ == "__main__":
    main()
