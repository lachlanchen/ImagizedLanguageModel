"""Expose the German lexical evidence selected from one native Egyptian line."""

import json


def serialize(cues):
    return json.dumps(cues, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def wordings(word):
    record = word["dictionary"]
    if not record:
        return []
    senses = record.get("wording", [])
    if not isinstance(senses, list) or any(
        not isinstance(s, str) or not s for s in senses
    ):
        raise ValueError("Invalid dictionary wording")
    return senses


def visible(words):
    cues = []
    for position, word in enumerate(words):
        if word["position"] != position:
            raise ValueError("Unexpected nonempty word order")
        senses = wordings(word)
        if senses:
            cues.append([position + 1, senses])
    return cues


def project(reader, png, mode="context"):
    if mode not in ("context", "focal"):
        raise ValueError("Select contextual or focal evidence")
    return visible(reader.predict(png, mode=mode)["words"])
