"""Freeze independently authored prompts from a local Qwen model before the optical fit."""

import json
import requests
from scripts.etym.word_graph import ROOT
from scripts.train_dictionary_parts import write_json

OUT = (
    ROOT / "references/evidence/lexical_request_transfer_v1/independent_questions.json"
)
PRIVATE = ROOT / "artifacts/lexical_request_transfer_v1"
CONTRASTS = [
    (
        "ancestor",
        "language",
        "English",
        "the specific ancestral word-form",
        "the name of the language of origin",
    ),
    (
        "root",
        "root_gloss",
        "English",
        "the root itself, written out",
        "the meaning of that root",
    ),
    ("oracle", "bronze", "traditional Chinese", "甲骨文字形", "金文字形"),
    ("bronze", "seal", "traditional Chinese", "金文字形", "小篆字形"),
    ("sense", "sound", "traditional Chinese", "這個字的意義", "這個字的現代讀音"),
]
MODEL = "qwen3:8b-q4_K_M"
HOST = "http://127.0.0.1:11434/api"
SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "minItems": 6,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "required": ["a", "b"],
            },
        }
    },
    "required": ["pairs"],
}


def main():
    if OUT.exists():
        raise FileExistsError("Question panel is frozen")
    PRIVATE.mkdir(exist_ok=True, parents=True)
    model = next(
        m
        for m in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if m["name"] == MODEL
    )
    rows = []
    for i, (a, b, language, one, two) in enumerate(CONTRASTS):
        for j, form in enumerate(("direct", "contrast")):
            instruction = (
                "Each question should ask directly for one field, without naming the other."
                if j == 0
                else "Each question must mention BOTH fields but request only ONE. Within a pair keep the construction and vocabulary nearly identical while changing which field is wanted. Include different natural constructions across the six pairs."
            )
            prompt = (
                f"Write six pairs of naturally phrased short questions for a person consulting a dictionary page, all in {language}. "
                f"In each pair a asks for {one}; b asks for {two}. {instruction} "
                "Vary the vocabulary and phrasing between pairs. No real headwords, placeholders, answers or commentary. "
                "Return JSON with key pairs, six objects with keys a and b."
            )
            cache = PRIVATE / f"qwen-{i}-{j}.json"
            if cache.exists():
                response = json.loads(cache.read_text())
            else:
                opt = dict(
                    temperature=0.75,
                    seed=261205 + i * 2 + j,
                    num_predict=1900,
                    num_ctx=4096,
                )
                r = requests.post(
                    HOST + "/chat",
                    json=dict(
                        model=MODEL,
                        messages=[dict(role="user", content=prompt)],
                        format=SCHEMA,
                        think=False,
                        stream=False,
                        options=opt,
                        keep_alive="3m",
                    ),
                    timeout=240,
                )
                r.raise_for_status()
                response = r.json()
                write_json(cache, response)
            pairs = json.loads(response["message"]["content"])["pairs"]
            if len(pairs) != 6 or any(
                not all(isinstance(z.get(k), str) and z[k].strip() for k in ("a", "b"))
                or z["a"] == z["b"]
                for z in pairs
            ):
                raise ValueError(f"Invalid independent author response {i} {j}")
            rows.append(
                dict(
                    relations=[a, b],
                    panel=form,
                    instruction=prompt,
                    seed=261205 + i * 2 + j,
                    pairs=pairs,
                )
            )
            print(a, b, form, len(pairs), flush=True)
    write_json(OUT, dict(author=MODEL, digest=model["digest"], rows=rows))


if __name__ == "__main__":
    main()
