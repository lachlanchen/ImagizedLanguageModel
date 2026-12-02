"""Obtain new independent request frames with explicit page-relative targets; preserve the first panel."""

import json
import requests
from scripts.author_evidenced_requests import OUT, WORK, MODEL, HOST, INTENTS
from scripts.train_dictionary_parts import write_json

SLOTS = {
    "English": {
        "origin": "the recorded origin of this entry, including the ancestral form, the contributing language and the recorded gloss if present",
        "term": "only the earlier written form cited for this entry",
        "language": "only the language that the ancestral form on this page belongs to",
        "gloss": "only the recorded meaning of the ancestral form, indicating if the entry leaves it unspecified",
    },
    "traditional Chinese": {
        "origin": "這個條目記載的語源，包括較早的詞形、所屬語言，以及有註明時的意思",
        "term": "這個條目所記錄的舊詞形本身",
        "language": "本頁所列早期詞形所屬的語言名稱",
        "gloss": "條目中早期詞形的含義，若沒寫則註明沒有記載",
    },
}


def main():
    dest = OUT / "qualified.json"
    if dest.exists():
        raise FileExistsError(dest)
    out = {}
    for j, (lang, slots) in enumerate(SLOTS.items()):
        cache = WORK / f"request-frames-{j}.json"
        prompt = (
            f"Write four different short, natural reader requests in {lang}. Each asks the reader to supply an object represented by the single placeholder ITEM. "
            "The entire object will replace ITEM as a noun phrase. Keep ITEM exactly as written once in each request. "
            "Do not identify or describe the object yourself or mention any word by name. Write open requests which can be satisfied by giving the requested information. Return a JSON array of requests in a field called frames."
        )
        schema = dict(
            type="object",
            properties=dict(
                frames=dict(
                    type="array", items=dict(type="string"), minItems=4, maxItems=4
                )
            ),
            required=["frames"],
        )
        if not cache.exists():
            resp = requests.post(
                HOST + "/chat",
                json=dict(
                    model=MODEL,
                    think=False,
                    messages=[dict(role="user", content=prompt)],
                    stream=False,
                    keep_alive=0 if j else "2m",
                    format=schema,
                    options=dict(seed=261245 + j, temperature=0.7, num_predict=512),
                ),
                timeout=240,
            )
            resp.raise_for_status()
            write_json(cache, resp.json())
        frames = json.loads(json.loads(cache.read_text())["message"]["content"])[
            "frames"
        ]
        assert len(set(frames)) == 4 and all(
            f.count("ITEM") == 1 for f in frames
        ), frames
        for k in INTENTS:
            out[f"{j}/{k}"] = [f.replace("ITEM", slots[k]) for f in frames]
    write_json(
        dest,
        dict(
            prompts=out,
            slots=SLOTS,
            author="Qwen3 8B authored four shared frames per language; project supplied field descriptions. Supplementary assessment after discovering first-author errors and before evaluation.",
        ),
    )


if __name__ == "__main__":
    main()
