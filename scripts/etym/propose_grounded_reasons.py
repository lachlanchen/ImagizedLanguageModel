"""Run the registered training-only, evidence-bound teacher with per-entry resume."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import requests

from scripts.author_history_routing_questions import HOST
from scripts.etym.author_origin_reasons import MODEL, store
from scripts.etym.build_origin_reasons import PRIVATE, OUT

JOB = PRIVATE / "grounded-teacher"
DEMOS = ("flaghopper", "mawk", "Kickapoo", "Trullan")
PROMPT = """Read the dictionary passage as evidence for why the headword acquired its name or sense. Return an answer of at most 35 words, the entity the reason refers to, a status, and one to three short exact quotations from this passage that support the relation. A named origin or translation alone is not a stated naming motivation. Preserve competing explanations and uncertainty. If the reason is about an ancestor or another entity, say what the limits of the evidence are. Answer only from the entry. Return the four JSON fields shown in the demonstrations."""
SCHEMA = dict(
    type="object",
    required=["answer", "entity", "status", "quotes"],
    properties=dict(
        answer=dict(type="string"),
        entity=dict(type="string"),
        status=dict(type="string", enum=["direct", "qualified", "insufficient"]),
        quotes=dict(type="array", minItems=1, maxItems=3, items=dict(type="string")),
    ),
)


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def decode(data):
    answer = json.loads(data["message"]["content"])
    if not isinstance(answer, dict) or not all(
        isinstance(answer.get(k), str) and answer[k].strip()
        for k in ("answer", "entity", "status")
    ):
        raise ValueError("Missing answer, referent or status")
    if (
        not isinstance(answer.get("quotes"), list)
        or not answer["quotes"]
        or not all(isinstance(q, str) and q for q in answer["quotes"])
    ):
        raise ValueError("Missing quotation")
    return answer


def run():
    target_file = OUT / "grounded_training.jsonl"
    annotations = list(map(json.loads, target_file.read_text().splitlines()))
    source_file = PRIVATE / "joined.jsonl"
    sources = {
        (r["head"], r["sense"], r["source_sha"]): r
        for r in map(json.loads, source_file.read_text().splitlines())
    }

    def passage(r):
        return sources[r["head"], r["sense"], r["source_sha"]]["source"]

    examples = []
    for name in DEMOS:
        r = next(r for r in annotations[:16] if r["head"] == name)
        s = passage(r)
        quotes = [s[a:b] for a, b in r["evidence"]]
        if len(quotes) > 3:
            # Preserve both the attribution/uncertainty and its stated motivation.
            quotes = [s[r["evidence"][0][0] : r["evidence"][1][1]], *quotes[2:]]
        examples.append(
            dict(
                headword=name,
                passage=s,
                response=dict(
                    entity="ancestral root" if name == "mawk" else name,
                    answer=r["answer"],
                    status="insufficient"
                    if r["status"] == "ancestral"
                    else r["status"],
                    quotes=quotes,
                ),
            )
        )
    system = PROMPT + "\n" + json.dumps(examples, ensure_ascii=False)
    tag = next(
        x
        for x in requests.get(HOST + "/tags", timeout=10).json()["models"]
        if x["name"] == MODEL
    )
    binding = dict(
        model=MODEL,
        digest=tag["digest"],
        prompt_sha=sha256(system.encode()).hexdigest(),
        source_sha=hashfile(source_file),
        annotations_sha=hashfile(target_file),
        code_sha=hashfile(Path(__file__)),
        headwords=[r["head"] for r in annotations[16:]],
    )
    assert len(annotations) == 32 and all(r["split"] == "train" for r in annotations)
    config = JOB / "config.json"
    if config.exists() and json.loads(config.read_text()) != binding:
        raise ValueError("Input or teacher changed since start")
    store(config, binding)
    if (JOB / "pilot.json").exists():
        raise FileExistsError(JOB / "pilot.json")
    all_rows = []
    for i, r in enumerate(annotations[16:]):
        s = passage(r)
        assert sha256(s.encode()).hexdigest() == r["source_sha"]
        fields = dict(headword=r["head"], sense=r["sense"], passage=s)
        item = dict(head=r["head"], sense=r["sense"], source_sha=r["source_sha"])
        for attempt in range(2):
            path = JOB / f"{i:02}-attempt{attempt}.json"
            if not path.exists():
                response = requests.post(
                    HOST + "/chat",
                    json=dict(
                        model=MODEL,
                        stream=False,
                        think=False,
                        format=SCHEMA,
                        messages=[
                            dict(role="system", content=system),
                            dict(
                                role="user",
                                content=json.dumps(fields, ensure_ascii=False),
                            ),
                        ],
                        options=dict(
                            num_gpu=0,
                            num_thread=5,
                            num_predict=300,
                            temperature=0.2,
                            seed=79107 + attempt,
                        ),
                    ),
                    timeout=500,
                )
                response.raise_for_status()
                store(path, response.json())
            try:
                result = decode(json.loads(path.read_text()))
            except (ValueError, KeyError, TypeError) as exc:
                item["format_error"] = str(exc)
                continue
            item.pop("format_error", None)
            item.update(proposal=result, attempt=attempt, raw_sha=hashfile(path))
            break
        all_rows.append(item)
        store(JOB / "partial.json", all_rows)
        print(
            i + 1,
            r["head"],
            "proposed" if "proposal" in item else "format error",
            flush=True,
        )
    store(JOB / "pilot.json", all_rows)


if __name__ == "__main__":
    JOB.mkdir(parents=True, exist_ok=True)
    with (JOB / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
