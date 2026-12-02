"""Freeze independently phrased questions and a new, gloss-balanced family panel before fitting."""

from collections import Counter
import json
from pathlib import Path
import os
import requests
from scripts.etym.dictionary_parts import ROOT, sha
from scripts.train_pictured_origin_prose import records
from scripts.train_dictionary_parts import write_json
from scripts.author_lexical_transfer_panel import HOST, MODEL

base = os.environ.get("ILM_EVIDENCED_DIR")
OUT = (
    Path(base) / "results" if base else ROOT / "references/evidence/evidenced_origin_v1"
)
MODELS = Path(base) / "models" if base else ROOT / "models/evidenced_origin"
WORK = Path(base) / "private" if base else ROOT / "artifacts/evidenced_origin_v1"
INTENTS = ("origin", "term", "language", "gloss")


def main():
    dest = OUT / "panel.json"
    if dest.exists():
        raise FileExistsError(dest)
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    old = json.loads(
        (ROOT / "references/evidence/pictured_origin_prose_v1/panel.json").read_text()
    )
    held = records("held")
    seen = {r["family"] for r in held if r["head"] in old["heads"]}
    counts = Counter()
    cohort = []
    for r in held:
        g = bool(r["values"][3])
        if r["family"] in seen or counts[g] >= 80:
            continue
        counts[g] += 1
        seen.add(r["family"])
        cohort.append(r["head"])
    assert len(cohort) == 160 and len(set(cohort)) == 160
    model = next(
        r
        for r in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if r["name"] == MODEL
    )
    prompts = {}
    descriptions = (
        "a brief etymological account giving the earlier written word, its language and the meaning if the entry supplies it",
        "only the earlier word or expression itself as spelled, with no explanation",
        "only the name of the earlier word's language, with no explanation",
        "only the recorded meaning of the earlier word; if it is missing, say it is unrecorded",
    )
    for j, lang in enumerate(("English", "traditional Chinese")):
        for i, kind in enumerate(INTENTS):
            instruction = (
                f"Independently author four genuinely different short questions in {lang} that real students might ask while looking at an English dictionary entry on a screen. "
                f"Each seeks {descriptions[i]}. Do not invent any headword or answer. The answers will be in the entry's original terminology. "
                "Use idiomatic wording; one question per string. Return JSON."
            )
            schema = dict(
                type="object",
                properties=dict(
                    questions=dict(
                        type="array", items=dict(type="string"), minItems=4, maxItems=4
                    )
                ),
                required=["questions"],
            )
            raw = WORK / f"author-{j}-{i}.json"
            if not raw.exists():
                response = requests.post(
                    HOST + "/chat",
                    json=dict(
                        model=MODEL,
                        messages=[dict(role="user", content=instruction)],
                        format=schema,
                        think=False,
                        stream=False,
                        keep_alive=0 if (j, i) == (1, 3) else "3m",
                        options=dict(
                            seed=261213 + 4 * j + i, temperature=0.8, num_predict=460
                        ),
                    ),
                    timeout=240,
                )
                response.raise_for_status()
                write_json(raw, response.json())
            items = json.loads(json.loads(raw.read_text())["message"]["content"])[
                "questions"
            ]
            assert len(items) == len(set(items)) == 4 and all(
                isinstance(t, str) and t.strip() for t in items
            )
            prompts[f"{j}/{kind}"] = items
    write_json(
        dest,
        dict(
            heads=cohort,
            prompts=prompts,
            model=MODEL,
            digest=model["digest"],
            previous=sha(
                ROOT / "references/evidence/pictured_origin_prose_v1/panel.json"
            ),
        ),
    )


if __name__ == "__main__":
    main()
