"""Commission independent questions before scoring the shared stage reader."""
import argparse
import json

import requests
from scripts.author_history_routing_questions import HOST
from scripts.train_page_inventory import ROOT, write_json

MODEL = "qwen3.5:9b-q8_0"
WORK = ROOT / "artifacts/shared_stage_v1"
OUT = ROOT / "references/evidence/shared_stage_v1"
NAMES = {"en": ("oracle-bone", "bronze", "small-seal"), "zh": ("甲骨文", "金文", "小篆")}


def draft(lang, attempt):
    names = NAMES[lang]
    language = "English" if lang == "en" else "traditional written Chinese"
    prompt = (
        f"Write natural questions in {language} to an illustrated dictionary. Use JSON with three arrays of strings. "
        f"In wanted_first write three different questions that ask for ONLY the {names[0]} specimen and explicitly "
        f"exclude {names[1]}. Mention {names[0]} first. In wanted_last write three more that ask for the same "
        f"thing but mention {names[1]} first. Each string must use both exact spellings, case-sensitive, just once. "
        "Vary syntax and vocabulary. The question must make sense if the two names are exchanged. "
        f"In history write four different requests for ALL available specimens from earliest to latest AND for "
        f"the original meaning. In each, name at least two of {', '.join(names)} as examples. Write full requests "
        "to the dictionary reader. No answers, headwords, commentary or placeholders."
    )
    path = WORK / f"author-{lang}-{attempt}.json"
    if path.exists():
        raise FileExistsError(path)
    model = next(m for m in requests.get(HOST + "/tags", timeout=10).json()["models"] if m["name"] == MODEL)
    response = requests.post(HOST + "/chat", json=dict(
        model=MODEL, stream=False, think=False, format="json", messages=[dict(role="user", content=prompt)],
        options=dict(num_gpu=0, seed=81221 + attempt, num_thread=4, temperature=0.8, num_predict=980),
    ), timeout=500)
    response.raise_for_status()
    write_json(path, dict(model_digest=model["digest"], prompt=prompt, response=response.json()))
    print(lang, attempt, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("language", nargs="+", choices=NAMES)
    cli.add_argument("--attempt", type=int, default=0)
    a = cli.parse_args()
    WORK.mkdir(exist_ok=True)
    for lang in a.language:
        draft(lang, a.attempt)
