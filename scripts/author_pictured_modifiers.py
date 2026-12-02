"""Freeze independently written contrasting requests before scoring any reader."""

import json
import requests
from scripts.author_history_routing_questions import HOST, MODEL
from scripts.train_page_inventory import ROOT, write_json

OUT = ROOT / "references/evidence/pictured_modifiers_v1"
WORK = ROOT / "artifacts/pictured_modifiers_v1"


def ask(lang, task, size, description, validate):
    keys = ["first", "second"] if task in ("gloss", "order") else ["frame"]
    schema = dict(
        type="object",
        properties={
            "items": dict(
                type="array",
                minItems=size,
                maxItems=size,
                items=dict(
                    type="object",
                    required=keys,
                    properties={k: dict(type="string") for k in keys},
                ),
            )
        },
        required=["items"],
    )
    prompt = f"Write {size} different natural examples in {lang} for a reader using an illustrated dictionary of historical Chinese writing. {description} Keep each request short, self-contained and free of specific character names. Use JSON only."
    for attempt in range(3):
        path = WORK / f"author-{lang}-{task}-{attempt}.json"
        if not path.exists():
            result = requests.post(
                HOST + "/chat",
                json=dict(
                    model=MODEL,
                    messages=[dict(role="user", content=prompt)],
                    format=schema,
                    think=False,
                    stream=False,
                    keep_alive="2m",
                    options=dict(
                        seed=7041 + attempt,
                        temperature=0.8,
                        num_gpu=0,
                        num_thread=3,
                        num_predict=1100,
                    ),
                ),
                timeout=240,
            )
            result.raise_for_status()
            write_json(path, result.json())
        try:
            items = json.loads(json.loads(path.read_text())["message"]["content"])[
                "items"
            ]
            if len(items) == size and all(
                all(isinstance(i[k], str) and i[k].strip() for k in keys)
                and validate(i)
                for i in items
            ):
                return items
        except (ValueError, KeyError):
            pass
        prompt += " Check all required placeholders, quantities and positions before returning."
    raise ValueError(f"Invalid wording list for {lang}/{task}")


def main():
    dest = OUT / "independent.json"
    if dest.exists():
        raise FileExistsError(dest)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = next(
        t
        for t in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if t["name"] == MODEL
    )
    pairs = []
    for lang, locale, names in [
        (
            "en",
            "English",
            ["oracle-bone form", "bronze inscription", "small-seal form"],
        ),
        ("zh", "traditional Chinese", ["甲骨文", "金文", "小篆"]),
    ]:
        for early in ("WANT", "OMIT"):
            late = "OMIT" if early == "WANT" else "WANT"
            rows = ask(
                locale,
                early,
                2,
                f"Each frame contains the exact ASCII words WANT and OMIT once each, in this order: {early} then {late}. Ask to see only WANT. The reader already knows or wishes to exclude OMIT. Write no translation of the placeholders.",
                lambda r: r["frame"].count(early) == r["frame"].count(late) == 1
                and r["frame"].index(early) < r["frame"].index(late),
            )
            for r in rows:
                for j in range(3):
                    k = (j + 1) % 3

                    def member(x, y):
                        return [
                            ("oracle", "bronze", "seal")[x],
                            r["frame"]
                            .replace("WANT", names[x])
                            .replace("OMIT", names[y]),
                        ]

                    pairs.append(
                        dict(
                            lang=lang,
                            kind="stage",
                            members=[member(j, k), member(k, j)],
                        )
                    )
        for task, kinds, spec in [
            (
                "gloss",
                ("full", "list"),
                "Each example is a pair of requests for all recorded specimens in historical order, earliest first. The first asks to include the entry's original meaning note. The second asks to omit that note. Use the same phrasing except for the change of intent.",
            ),
            (
                "order",
                ("list", "reverse"),
                "Each example is a pair of requests for all the forms alone with no gloss. The first wants the earliest first, progressing to the most recent. The second wants the opposite order. Keep the requests otherwise equivalent.",
            ),
        ]:
            for r in ask(locale, task, 4, spec, lambda r: r["first"] != r["second"]):
                pairs.append(
                    dict(
                        lang=lang,
                        kind=task,
                        members=list(zip(kinds, (r["first"], r["second"]))),
                    )
                )
    write_json(dest, dict(author=MODEL, digest=tag["digest"], pairs=pairs))


if __name__ == "__main__":
    main()
