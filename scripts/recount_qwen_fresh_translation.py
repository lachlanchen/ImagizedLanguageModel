"""Check the sealed ballots against archived response bytes and export fixed-order specimens."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import compare_qwen_pictured_translation as prior

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/qwen_fresh_translation"
FRESH = ROOT / "references/evidence/fresh_translation_sources"
FREEZE = "209d930f7775bbd9583572210aa82b495d3083443e08630a4dff3aecbaceee2f"
PACKET = "b25419dbafbf8bca4e021bfbe86e8a215e3ee20d13bc250d3ad043971533c14a"


def read(name):
    return json.loads((PUBLIC / name).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recount(ballot_sha):
    for name, h in (
        ("freeze.json", FREEZE),
        ("reading/packet.json", PACKET),
        ("reading/ballot.json", ballot_sha),
    ):
        prior.validate(PUBLIC / name, h)
    for name, h in read("freeze.json")["files"].items():
        prior.validate(PUBLIC / name, h)
    with (FRESH / "sources.jsonl").open("rb") as f:
        sources = {r["id"]: r for r in map(json.loads, f)}
    with (FRESH / "source_credits.jsonl").open("rb") as f:
        credits = {r["id"]: r for r in map(json.loads, f)}
    panel = read("reading/packet.json")
    ballot = read("reading/ballot.json")
    cards = {c["id"]: c for c in panel["cards"]}
    votes = {v["id"]: v for v in ballot["votes"]}
    mapping = read("reading/mapping.json")["mapping"]
    ordered = read("plan.json")["sources"]
    outputs = {r["id"]: r for r in read("outputs.json")}
    require(
        len(set(ordered)) == len(cards) == len(votes) == len(mapping) == 32
        and set(mapping) == set(cards) == set(votes)
        and set(mapping.values()) == set(ordered) == set(outputs),
        "Incomplete review or release",
    )
    require(ballot["packet_sha256"] == PACKET, "Ballot packet differs")
    card_for = {source_id: card_id for card_id, source_id in mapping.items()}
    counts = Counter()
    first = {}
    with ZipFile(PUBLIC / "raw.zip") as raw, ZipFile(
        PUBLIC / "pixels.zip"
    ) as pixels, ZipFile(FRESH / "sources.zip") as originals:
        for ident in ordered:
            indx = card_for[ident]
            r, v, c = outputs[ident], votes[indx], cards[indx]
            s = sources[ident]
            source = originals.read(s["member"])
            response = raw.read(ident + ".utf8")
            http = raw.read(ident + ".http")
            text = response.decode("utf-8")
            answer = pixels.read(c["answer_png"] + ".png")
            require(
                c["source"] == s["source_text"]
                and s["png_sha256"]
                == c["source_png"]
                == r["source_png"]
                == sha256(source).hexdigest()
                and source == pixels.read(c["source_png"] + ".png"),
                "Displayed Chinese differs",
            )
            require(
                text == c["answer"] == r["text"]
                and sha256(response).hexdigest() == r["utf8_sha256"]
                and answer == prior.render(text)
                and sha256(answer).hexdigest() == c["answer_png"] == r["answer_png"],
                "Displayed answer differs",
            )
            require(
                sha256(http).hexdigest() == r["http_sha256"], "Changed server response"
            )
            success = r["status"] == "ok"
            if success:
                body = json.loads(http)
                require(
                    body["done"]
                    and body["done_reason"] == r["done_reason"]
                    and body["message"]["content"] == text,
                    "Original model response differs",
                )
            natural = success and r["done_reason"] == "stop"
            covered = (
                bool(text.strip())
                and v["fidelity"] == "supported"
                and (
                    v["grammatical"],
                    v["complete"],
                    v["specific"],
                    v["omission"],
                    v["unsupported"],
                )
                == ("yes", "yes", "yes", "no", "no")
            )
            whole = covered and natural
            counts.update(
                dict(
                    whole=whole,
                    visible=covered,
                    partial=v["partial"] == "yes",
                    natural=natural,
                    empty=not text.strip(),
                    cap=r["done_reason"] == "length",
                )
            )
            label = "first_success" if whole else "first_failure"
            if label not in first:
                first[label] = ident
                folder = PUBLIC / "specimens" / label
                prior.save(folder / "source.png", source)
                prior.save(folder / "answer.png", answer)
                prior.save(folder / "answer.utf8", response)
                prior.save(
                    folder / "case.json",
                    prior.dump(
                        dict(
                            id=ident,
                            card_id=indx,
                            source=s["source_text"],
                            source_credit=credits[ident],
                            answer=text,
                            stop=r["done_reason"],
                            whole=whole,
                            vote=v,
                            source_png_sha256=c["source_png"],
                            answer_png_sha256=c["answer_png"],
                        )
                    ),
                )
    result = read("result.json")
    require(
        result["counts"] == dict(counts)
        and all(result[k] == first.get(k) for k in ("first_success", "first_failure")),
        "Recount disagrees with primary join",
    )
    summary = dict(
        freeze_sha256=FREEZE,
        packet_sha256=PACKET,
        ballot_sha256=ballot_sha,
        joined_result_sha256=prior.H(PUBLIC / "result.json"),
        n=len(ordered),
        counts=dict(counts),
        specimens=first,
        implementation_sha256=prior.H(Path(__file__)),
    )
    prior.save(PUBLIC / "recount.json", prior.dump(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ballot-sha256", required=True)
    recount(cli.parse_args().ballot_sha256)
