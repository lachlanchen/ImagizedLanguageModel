"""Construct immutable source-only Qwen topic requests on canonical rubbing PNGs."""

import base64
from collections import defaultdict
from pathlib import Path

from scripts import compare_seal_gloss_qwen as previous, write_tla_glossary as wire
from scripts.etym import oracle_account_data as reader

ROOT = reader.ROOT
PUBLIC = ROOT / "references/evidence/hyz_topic_qwen"
WORK = ROOT / "artifacts/hyz_topic_qwen"
PROTOCOL = ROOT / "references/hyz_topic_qwen_protocol.md"
SOURCE = ROOT / "references/evidence/schwartz_proposition/topic.sources.json"
BRIDGE = ROOT / "references/evidence/hyz_accounts/reader_replay.json"
PINS = {
    PROTOCOL: "b08e46bf4a386d20beba677b26cbb39b2aebf0bc7fec3180b56346b057eef520",
    SOURCE: "10613d1057dc7449a9d68d77acf6157abfab9b5ef03def3d2f0d9a5470434276",
    BRIDGE: "5769af40152e35f32ca574516f4301fd183a1652729a0f44bcb4d4ce6b71181a",
    reader.PUBLIC
    / "preparation.json": "df50499c1340fa139cd1c91455e06ca368963a0cf8d232071b3582e8f3f0896e",
}
CODES = (
    "communication",
    "health",
    "hunting_warfare",
    "movement",
    "prognosis",
    "ritual",
    "transfer",
    "weather",
)
SYSTEM = (
    "What is the main subject of this account? Answer with exactly one of these codes: "
    + ", ".join(CODES)
    + ". If the picture is insufficient, answer unavailable. Give only the code."
)


def request(png):
    return wire.compact(
        dict(
            model=wire.TAG,
            stream=False,
            keep_alive="15m",
            options=previous.OPTIONS,
            messages=[
                dict(role="system", content=SYSTEM),
                dict(
                    role="user",
                    content="",
                    images=[base64.b64encode(png).decode("ascii")],
                ),
            ],
        )
    )


def ranking(prefix, identifier):
    return wire.digest((prefix + "|" + identifier).encode()), identifier


def prepare():
    for p, sha in PINS.items():
        previous.service.bound(p, sha)
    available = previous.service.load(SOURCE)
    wire.require(
        len(available) == len({r["reader_id"] for r in available}) == 76,
        "Incomplete strict topic roster",
    )
    groups = defaultdict(list)
    for row in available:
        groups[row["piece"]].append(row)
    ordering = sorted(groups, key=lambda p: ranking("hyz-topic-qwen-piece-v1", p))
    optical = {r["id"]: r for r in reader.roster("huadong")}
    cases = []
    bodies = []
    for p in ordering[:48]:
        selected = min(
            groups[p],
            key=lambda r: ranking("hyz-topic-qwen-account-v1", r["reader_id"]),
        )
        row = optical[selected["reader_id"]]
        png = reader.strip(row, "rubbing")
        sha = wire.digest(png)
        wire.require(
            row["piece"] == p
            and sha
            == row["sources"]["rubbing"]
            == selected["reader_64_rubbing_sha256"],
            "Changed canonical rubbing",
        )
        body = request(png)
        cases.append(
            dict(
                id=selected["id"],
                piece=p,
                reader_id=row["id"],
                account=selected["account"],
                tier=selected["tier"],
                source=sha,
                request_sha256=wire.digest(body),
            )
        )
        bodies.append(body)
    binding = {str(p.relative_to(ROOT)): sha for p, sha in PINS.items()}
    for p in (
        Path(__file__).resolve(),
        Path(reader.__file__),
        Path(wire.__file__),
        Path(previous.__file__),
    ):
        binding[str(p.relative_to(ROOT))] = wire.file_hash(p)
    return dict(
        bindings=binding,
        question=SYSTEM,
        codes=list(CODES),
        options=previous.OPTIONS,
        model=wire.TAG,
        manifest_sha256=wire.MANIFEST_SHA,
        eligible=len(available),
        pieces=len(groups),
        cases=cases,
    ), bodies


if __name__ == "__main__":
    plan, _ = prepare()
    path = PUBLIC / "reservation.json"
    wire.immutable(path, wire.compact(plan))
    print(wire.file_hash(path), len(plan["cases"]))
