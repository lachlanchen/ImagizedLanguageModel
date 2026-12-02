"""Obtain scope frames with explicit independently authored requested and rejected slots."""

import json
import requests
from scripts.author_lexical_transfer_panel import CONTRASTS, HOST, MODEL
from scripts.lexical_request_data import RESULT, PRIVATE
from scripts.train_dictionary_parts import write_json


def main():
    out = RESULT / "scope_frames.json"
    if out.exists():
        raise FileExistsError("Scope frames already frozen")
    frames = {}
    for loc in ("English", "traditional Chinese"):
        frames[loc] = []
        for reverse in (False, True):
            first, second = ("OMIT", "WANT") if reverse else ("WANT", "OMIT")
            p = f"As an independent examiner write three short, distinct dictionary lookup instructions in {loc}. Each must contain literal placeholder strings WANT and OMIT once each. A reader must return WANT and leave out OMIT. Each sentence must put {first} before {second}. Use varied natural grammar, do not supply any definitions or words for placeholders. JSON object with array frames of 3 strings."
            for trial in range(3):
                response = requests.post(
                    HOST + "/chat",
                    json=dict(
                        model=MODEL,
                        messages=[dict(role="user", content=p)],
                        format={
                            "type": "object",
                            "properties": {
                                "frames": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                }
                            },
                            "required": ["frames"],
                        },
                        think=False,
                        stream=False,
                        options=dict(
                            seed=261210 + trial, temperature=0.65, num_predict=500
                        ),
                    ),
                    timeout=180,
                )
                response.raise_for_status()
                raw = response.json()
                write_json(PRIVATE / f"frames-{loc}-{reverse}-{trial}.json", raw)
                rows = json.loads(raw["message"]["content"])["frames"]
                if len(set(rows)) == 3 and all(
                    v.count("WANT") == v.count("OMIT") == 1
                    and v.index(first) < v.index(second)
                    for v in rows
                ):
                    break
                p += f" Correction: put {first} first and {second} second exactly once each in each string."
            else:
                raise ValueError("Unusable frame layout")
            frames[loc].extend(rows)
    groups = []
    for a, b, loc, x, y in CONTRASTS:

        def fill(frame, m, n):
            return frame.replace("WANT", m).replace("OMIT", n)

        groups.append(
            dict(
                relations=[a, b],
                panel="scope",
                pairs=[dict(a=fill(v, x, y), b=fill(v, y, x)) for v in frames[loc]],
            )
        )
    write_json(out, dict(author=MODEL, frames=frames, rows=groups))
    print(frames)


if __name__ == "__main__":
    main()
