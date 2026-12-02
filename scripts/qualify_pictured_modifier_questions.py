"""Collect a second independent, unconstrained bilingual author response, then freeze validated pairs."""

import argparse
import json
from pathlib import Path
import requests
from scripts.author_pictured_modifiers import HOST, OUT, WORK
from scripts.train_page_inventory import write_json, sha

MODEL = "qwen3.5:9b-q8_0"
SPEC = """You are writing a blind evaluation set for a pictured Chinese historical dictionary. Produce natural requests to an assistant looking at a real illustrated entry. Use {language}. Return a JSON object with a single key items.
{task}
Do not answer any request. Do not mention specific characters. All examples must be distinct. All statements should be complete, idiomatic sentences."""
TASKS = {
    "stage": "Write four natural and different requests asking for one particular specimen while excluding a different one. Use exactly the literal placeholder {want} in place of the requested specimen and {omit} for the unwanted specimen. The first two sentences should mention {want} first, the last two should mention {omit} first. The rest of every sentence must make clear which is wanted. items is an array of four strings.",
    "gloss": "Write four distinct pairs of requests. Each pair is an array of two strings. Both strings in every pair ask for ALL recorded forms of the character from earliest to latest. In the first string ask also for the dictionary's original meaning note. In the second ask explicitly to leave that note out. Preserve most of the wording within each pair and vary it across pairs. items is an array of four such pairs.",
    "order": "Write four distinct pairs of requests. Each pair is an array of two strings asking to present ALL of the recorded forms alone without commentary. In the first string demand order from earliest to most recent, in its partner demand most recent to earliest. Never restrict the request to just one form. Preserve most wording within a pair; vary it between pairs. items is an array of four such pairs.",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    raw = WORK / "second-author"
    raw.mkdir(exist_ok=True)
    dest = OUT / "qualified_questions.json"
    if dest.exists():
        raise FileExistsError(dest)
    pairs = []
    bindings = {}
    for language, lang, names in (
        (
            "English",
            "en",
            ["oracle-bone form", "bronze inscription", "small-seal form"],
        ),
        ("traditional written Chinese", "zh", ["甲骨文", "金文", "小篆"]),
    ):
        for kind, task in TASKS.items():
            path = raw / (lang + "-" + kind + ".json")
            if not path.exists():
                if a.freeze:
                    raise FileNotFoundError(path)
                response = requests.post(
                    HOST + "/chat",
                    json=dict(
                        model=MODEL,
                        think=False,
                        format="json",
                        stream=False,
                        keep_alive="2m",
                        messages=[
                            dict(
                                role="user",
                                content=SPEC.format(language=language, task=task),
                            )
                        ],
                        options=dict(
                            temperature=0.8,
                            seed=9062,
                            num_gpu=0,
                            num_thread=5,
                            num_predict=1050,
                        ),
                    ),
                    timeout=360,
                )
                response.raise_for_status()
                write_json(path, response.json())
            if not a.freeze:
                continue
            items = json.loads(json.loads(path.read_text())["message"]["content"])[
                "items"
            ]
            assert len(items) == 4 and len(set(map(str, items))) == 4
            bindings[path.name] = sha(path)
            for i, item in enumerate(items):
                if kind == "stage":
                    assert (
                        item.count("{want}") == item.count("{omit}") == 1
                        and ((item.index("{want}") < item.index("{omit}")) == (i < 2))
                        and len(
                            item.replace("{want}", "").replace("{omit}", "").strip()
                        )
                        > 3
                    )
                    for j in range(3):
                        k = (j + 1) % 3

                        def member(x, y):
                            return [
                                ["oracle", "bronze", "seal"][x],
                                item.replace("{want}", names[x]).replace(
                                    "{omit}", names[y]
                                ),
                            ]

                        pairs.append(
                            dict(
                                lang=lang,
                                kind=kind,
                                members=[member(j, k), member(k, j)],
                            )
                        )
                else:
                    assert (
                        len(item) == 2
                        and all(isinstance(q, str) for q in item)
                        and item[0] != item[1]
                    )
                    kinds = ("full", "list") if kind == "gloss" else ("list", "reverse")
                    pairs.append(
                        dict(lang=lang, kind=kind, members=list(zip(kinds, item)))
                    )
    if a.freeze:
        write_json(dest, dict(author=MODEL, bindings=bindings, pairs=pairs))


if __name__ == "__main__":
    main()
