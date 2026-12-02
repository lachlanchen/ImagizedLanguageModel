"""Ask a local independent author for pictured history requests before routing any of them."""

import json
import requests
from scripts.train_page_inventory import OUT, WORK, TYPES, write_json

MODEL = "qwen3:8b-q4_K_M"
HOST = "http://127.0.0.1:11434/api"
TASKS = (
    "show every recorded specimen in conventional earliest-to-latest order and quote the entry's original-meaning note",
    "show all specimens from earliest to latest without a meaning note",
    "give just the specimen sequence, latest to earliest",
    "show only the form from an oracle-bone inscription",
    "show only the form in a bronze inscription",
    "show only the small-seal form",
)


def main():
    dest = OUT / "second_author.json"
    if dest.exists():
        raise FileExistsError(dest)
    model = next(
        m
        for m in requests.get(HOST + "/tags", timeout=5).json()["models"]
        if m["name"] == MODEL
    )
    result = {}
    for i, (lang, language) in enumerate(
        [("en", "English"), ("zh", "traditional written Chinese")]
    ):
        result[lang] = {}
        for j, (kind, task) in enumerate(zip(TYPES, TASKS, strict=True)):
            raw = WORK / f"author-{lang}-{kind}.json"
            if not raw.exists():
                prompt = f"Write exactly two distinct natural questions in {language}. A reader has an illustrated Chinese etymology entry open. In BOTH questions they want this action: {task}. Write only the reader’s requests. Each should stand on its own, avoid a particular character name, and keep under 135 characters. Return JSON with a questions array of two strings."
                response = requests.post(
                    HOST + "/chat",
                    json={
                        "model": MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "think": False,
                        "stream": False,
                        "keep_alive": "0s" if i == 1 and j == 5 else "2m",
                        "format": {
                            "type": "object",
                            "properties": {
                                "questions": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                }
                            },
                            "required": ["questions"],
                        },
                        "options": {
                            "seed": 21130 + 6 * i + j,
                            "num_gpu": 0,
                            "num_thread": 3,
                            "num_predict": 320,
                            "temperature": 0.7,
                        },
                    },
                    timeout=160,
                )
                response.raise_for_status()
                write_json(raw, response.json())
            qs = json.loads(json.loads(raw.read_text())["message"]["content"])[
                "questions"
            ]
            assert len(qs) == 2 and all(isinstance(q, str) and q.strip() for q in qs)
            result[lang][kind] = qs
    write_json(
        dest,
        dict(
            model=MODEL,
            digest=model["digest"],
            questions=result,
            note="First two returned questions per operation and language. Generated without candidate weights, answers or training wordings.",
        ),
    )


if __name__ == "__main__":
    main()
