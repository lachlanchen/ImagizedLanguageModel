"""Request individual types of fresh questions after a draft fails semantic review."""

import argparse
import requests
from scripts.author_history_routing_questions import HOST
from scripts.author_shared_stage_requests import MODEL, NAMES, WORK
from scripts.train_page_inventory import write_json


def supplement(lang, kind, attempt):
    dest = WORK / f"extra-{lang}-{kind}-{attempt}.json"
    if dest.exists():
        raise FileExistsError(dest)
    x, y, _ = NAMES[lang]
    if kind == "last":
        instruction = (
            f"Write four separate requests. The reader ALREADY HAS the {y} illustration. They NEED the {x} illustration. "
            f"In each question, FIRST mention {y} as the thing to set aside, and THEN ask for {x}. "
            f"Use '{y}' and '{x}' exactly once each. Keep this order and meaning in every question. "
            "Vary the reason and construction. Make each request natural if the two names are swapped."
        )
    elif kind == "first":
        instruction = (
            f"Write four separate requests. Each asks for the illustration of {x}, then excludes the illustration of {y}. "
            f"Use '{x}' and '{y}' exactly once in this order. Vary the reason and sentence structure. "
            "Make each request natural if the two names are swapped."
        )
    else:
        instruction = (
            f"A single dictionary entry for a single Chinese word has ONE original meaning and several historical specimens. "
            f"Write six requests to its editor. For each request ask for two things: "
            f"(1) every available specimen sorted by date, oldest to newest, naming {x} and {y} as examples, "
            "(2) the single original meaning of THE HEADWORD. Do not name a particular headword. "
            "Keep questions short and vary phrasing. Never ask for meanings of each form. "
            "Give no actual history or dates. Do not add modern stages or offer hypothetical answers."
        )
    if lang == "zh":
        instruction += (
            " Stories about the editor's needs are welcome, but the words earliest, original form, archaic, modern,"
            " older, later, writing surface and historical development must never describe either of the two example names"
            " in a selection request. Both names are interchangeable labels for options. Use plain Chinese without markdown."
            " In history questions, avoid asserting any ordering between named examples or giving dates."
        )
    prompt = (
        "Use "
        + ("natural English" if lang == "en" else "natural traditional Chinese")
        + " throughout. "
        + instruction
        + ' Return {"requests": ["...", "..."]}.'
    )
    result = requests.post(
        HOST + "/chat",
        json=dict(
            model=MODEL,
            stream=False,
            think=False,
            format="json",
            messages=[dict(role="user", content=prompt)],
            options=dict(
                num_gpu=0,
                num_thread=5,
                temperature=0.72,
                seed=99107 + attempt,
                num_predict=620,
            ),
        ),
        timeout=450,
    )
    result.raise_for_status()
    write_json(dest, dict(prompt=prompt, response=result.json()))
    print(lang, kind, attempt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", help="Language and task joined by a hyphen")
    p.add_argument("--attempt", type=int, default=0)
    a = p.parse_args()
    for task in a.tasks:
        l, k = task.split("-")
        if l not in NAMES or k not in {"first", "last", "history"}:
            raise ValueError(task)
        supplement(l, k, a.attempt)
