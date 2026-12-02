"""Fill missing frames with a separately bound local author and a structured response."""

import requests
from scripts.author_history_routing_questions import HOST
from scripts.author_shared_stage_requests import NAMES, WORK
from scripts.train_page_inventory import write_json


def main():
    model = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    digest = next(
        t["digest"]
        for t in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if t["name"] == model
    )
    for lang, (a, b, c) in NAMES.items():
        dest = WORK / f"fallback-{lang}.json"
        if dest.exists():
            continue
        language = "English" if lang == "en" else "traditional Chinese"
        prompt = (
            f"You are writing {language} questions for a reader of an illustrated historical dictionary. "
            "The reader can copy existing pictures and the meaning note. Each item should be a single natural request. "
            f"In wanted_first: five requests to copy just the {a} form, excluding {b}. Keep both names in that order. "
            f"In wanted_last: five requests which first decline the {b} form, then ask to see the {a} form. "
            f"Write both names exactly once each, lowercase as supplied, without additional names. "
            "On exchanging the two names the sentence must still make sense. Avoid mentioning real dates, which form is older, "
            "or media such as bones or vessels. Vary phrasing, context and punctuation. Do not commission artwork. "
            f"In history: five requests for every attested form of one character in order of date, earliest first, plus the "
            f"dictionary's original meaning for that character. Mention the two literal names {a} and {b} as examples. "
            "There is one meaning shared by all forms. Do not provide a historical order yourself. Do not ask for an explanation "
            "of each stage. Avoid headwords or markdown. Return the three lists of plain strings."
        )
        fields = ("wanted_first", "wanted_last", "history")
        schema = dict(
            type="object",
            required=list(fields),
            properties={
                k: dict(type="array", minItems=5, maxItems=5, items=dict(type="string"))
                for k in fields
            },
        )
        resp = requests.post(
            HOST + "/chat",
            json=dict(
                model=model,
                format=schema,
                stream=False,
                messages=[dict(role="user", content=prompt)],
                options=dict(
                    num_gpu=0,
                    num_thread=5,
                    seed=5971,
                    temperature=0.7,
                    num_predict=1350,
                ),
            ),
            timeout=800,
        )
        resp.raise_for_status()
        write_json(dest, dict(model_digest=digest, prompt=prompt, response=resp.json()))
        print(lang, flush=True)


if __name__ == "__main__":
    main()
