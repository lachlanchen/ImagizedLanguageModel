"""Preserve a controlled set of actual dictionary questions and the author's paraphrases before scoring."""

import json
import requests
from scripts.author_evidenced_requests import OUT, WORK, MODEL, HOST
from scripts.train_dictionary_parts import write_json

SEEDS = {
    "0/origin": "Please explain the origin given on this page. Include its earlier form, the source language and any meaning the entry provides.",
    "0/term": "I only want the spelling of the older word from which this entry derives. What is it?",
    "0/language": "What is the name of the language of the older form shown here? Give just the language.",
    "0/gloss": "What does the source word mean according to this entry? Give just that meaning, or indicate that the entry does not say.",
    "1/origin": "請根據本頁說明這個詞的來歷，寫出它的前身、來源語言，以及條目有交代的詞義。",
    "1/term": "本頁所列的早期詞形怎樣拼寫？我只想看這個原詞。",
    "1/language": "條目中早期的那個詞屬於哪種語言？只寫語言名稱。",
    "1/gloss": "這裡所列的早期詞形是什麼意思？請只給出其詞義，沒有註解就說未記載。",
}


def main():
    dest = OUT / "paraphrases.json"
    if dest.exists():
        raise FileExistsError(dest)
    results = {}
    for i, (key, q) in enumerate(SEEDS.items()):
        prompt = (
            "Paraphrase the QUESTION below three times in its original language. Preserve all requested facts, the open nature of the question, and the absence of a specific headword. "
            "This is about an etymology dictionary page. Do not answer the question. Do not add any named word or yes/no candidate answer. Return three strings.\nQUESTION: "
            + q
        )
        f = WORK / f"paraphrases-{i}.json"
        schema = {
            "type": "object",
            "properties": {
                "variants": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": {"type": "string"},
                }
            },
            "required": ["variants"],
        }
        if not f.exists():
            response = requests.post(
                HOST + "/chat",
                json=dict(
                    model=MODEL,
                    think=False,
                    messages=[dict(role="user", content=prompt)],
                    format=schema,
                    stream=False,
                    keep_alive=0 if i == 7 else "2m",
                    options=dict(seed=261258 + i, num_predict=650, temperature=0.4),
                ),
                timeout=240,
            )
            response.raise_for_status()
            write_json(f, response.json())
        variants = json.loads(json.loads(f.read_text())["message"]["content"])[
            "variants"
        ]
        assert len(variants) == 3
        results[key] = [q, *variants]
    write_json(
        dest,
        dict(
            prompts=results,
            seeds=SEEDS,
            author=MODEL,
            scope="Project specified eight dictionary questions. Qwen paraphrased each three times. No fit had been evaluated.",
        ),
    )


if __name__ == "__main__":
    main()
