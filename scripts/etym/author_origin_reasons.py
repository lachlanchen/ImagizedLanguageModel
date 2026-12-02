"""Prepare source-bound English explanation targets on the training partition using one local teacher."""

import argparse
import fcntl
from hashlib import sha256
import json
import requests

from scripts.etym.build_origin_reasons import PRIVATE, ROOT, digest

HOST = "http://127.0.0.1:11434/api"
MODEL = "qwen3.5:9b-q8_0"
JOB = PRIVATE / "teacher"
EVIDENCE = ROOT / "references/evidence/origin_reason_teacher_v1"
PROMPT = """Read the supplied etymological dictionary entries. For each explain in one modern-English sentence why that word got its name or its stated sense. Explain the attested motivating fact in your own words. Be specific about the right entity; preserve the source's degree of certainty. If the passage only explains the name of a different entity, or no supported reason can be given, put NO_SUPPORTED_REASON. Do not add facts from memory. Limit each answer to 35 words. Return a JSON object with key answers mapping each supplied item ID to its answer string."""


def store(path, data):
    tmp = path.with_suffix(".stage")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def run(mode):
    entries = [
        r
        for r in map(json.loads, (PRIVATE / "joined.jsonl").open())
        if r["split"] == "train"
    ]
    entries.sort(
        key=lambda r: (
            digest("why-teacher-pilot|" + r["source_sha"]),
            r["head"],
            r["sense"] or 0,
        )
    )
    assert len(entries) == 663
    if mode == "bulk":
        report = json.loads((EVIDENCE / "pilot_review.json").read_text())
        if (
            not report["passed"]
            or report["pilot_sha"]
            != sha256((JOB / "pilot.json").read_bytes()).hexdigest()
        ):
            raise ValueError("The measured pilot review has not qualified this teacher")
    selected = entries[:16] if mode == "pilot" else entries[16:]
    teacher = next(
        m
        for m in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if m["name"] == MODEL
    )
    binding = dict(
        model=MODEL,
        model_digest=teacher["digest"],
        prompt_sha=digest(PROMPT),
        batch=4,
        seed=72105,
        source=sha256((PRIVATE / "joined.jsonl").read_bytes()).hexdigest(),
    )
    receipt = JOB / "config.json"
    if receipt.exists():
        if binding != json.loads(receipt.read_text()):
            raise ValueError("Source or teacher changed")
    else:
        store(receipt, binding)
    complete = []
    for i in range(0, len(selected), 4):
        batch = selected[i : i + 4]
        records = {
            str(j + 1): dict(headword=r["head"], sense=r["sense"], passage=r["source"])
            for j, r in enumerate(batch)
        }
        body = json.dumps(records, ensure_ascii=False)
        key = digest(body)
        raw = JOB / (key + ".json")
        for attempt in range(3):
            if raw.exists():
                break
            saved = JOB / (key + f"-attempt{attempt}.json")
            if not saved.exists():
                payload = dict(
                    model=MODEL,
                    think=False,
                    stream=False,
                    format="json",
                    keep_alive="2m",
                    messages=[
                        dict(role="system", content=PROMPT),
                        dict(role="user", content=body),
                    ],
                    options=dict(
                        seed=72105 + attempt,
                        num_gpu=0,
                        num_thread=5,
                        num_predict=520,
                        temperature=0.2,
                    ),
                )
                resp = requests.post(HOST + "/chat", json=payload, timeout=420)
                resp.raise_for_status()
                store(saved, resp.json())
            try:
                decoded = json.loads(
                    json.loads(saved.read_text())["message"]["content"]
                )
                answers = (
                    decoded.get("answers", decoded) if isinstance(decoded, dict) else {}
                )
                if set(answers) == set(records) and all(
                    isinstance(x, str) and x.strip() for x in answers.values()
                ):
                    store(
                        raw,
                        [
                            dict(
                                head=r["head"],
                                sense=r["sense"],
                                source_sha=r["source_sha"],
                                answer=answers[str(j + 1)].strip(),
                                attempt=attempt,
                                raw_sha=sha256(saved.read_bytes()).hexdigest(),
                            )
                            for j, r in enumerate(batch)
                        ],
                    )
            except (TypeError, ValueError, KeyError):
                pass
        if not raw.exists():
            raise ValueError(f"Teacher returned no valid batch at {i}")
        complete.extend(json.loads(raw.read_text()))
        print(mode, i + len(batch), len(selected), flush=True)
    store(JOB / (mode + ".json"), complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "bulk"])
    args = parser.parse_args()
    JOB.mkdir(parents=True, exist_ok=True)
    with (JOB / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode)
