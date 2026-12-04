"""Join frozen cue tokens to literal responses and authentic references after assessor release."""

import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from scripts import prepare_tla_glossary_echo as prep
from scripts.etym import tla_glossary_translation_data as data
from scripts.etym import tla_translation_data as native

INVENTORY_SHA = "f90f2e8f2ad7b1c3be1e70c29ac5b44cb624ef0eba6fdf92c902e4566981a3ee"
ARMS = (*prep.SIDES, "exchanged", "none", "nearest")
QWEN = prep.EVIDENCE / "tla_glossary_translation"
ASSESS = prep.RESERVATION.parent


def positions(text):
    locations = defaultdict(list)
    for i, word in enumerate(prep.runs(text)):
        locations[word].append(i)
    return locations


def join_one(source, answers, entries):
    """Consume only an authenticated, ordered recipient and its attached alternatives."""
    response_words = {k: positions(answers[k]["text"]) for k in ARMS}
    references = []
    for e in entries:
        raw = e["target_text"]
        visible = prep.outside(raw)
        references.append(
            (e["id"], positions(raw), None if visible is None else positions(visible))
        )
    units = []
    for u in source["units"]:
        word = u["word"]
        hits = {arm: response_words[arm].get(word, []) for arm in ARMS}
        matched = [
            dict(
                id=id_,
                raw_run_indices=raw[word],
                outside_run_indices=None if visible is None else visible.get(word, []),
            )
            for id_, raw, visible in references
            if word in raw
        ]
        context, focal = map(bool, (hits["context"], hits["focal"]))
        transition = {
            (True, False): "gain",
            (False, True): "loss",
            (True, True): "both",
            (False, False): "neither",
        }[context, focal]
        units.append(
            dict(
                **u,
                hits=hits,
                matched_references=matched,
                attested=bool(matched),
                attested_outside_brackets=any(
                    ref["outside_run_indices"] for ref in matched
                ),
                transition=transition,
            )
        )
    return dict(
        **{
            k: source[k]
            for k in ("id", "component", "split", "source", "changed_positions")
        },
        references=[r[0] for r in references],
        malformed_reference_brackets=sum(r[2] is None for r in references),
        arms={
            arm: dict(
                stop=answers[arm]["stop"],
                png=answers[arm]["png"],
                empty=not answers[arm]["text"].strip(),
                utf8_sha256=native.H(answers[arm]["text"].encode()),
                unit_hits=sum(bool(u["hits"][arm]) for u in units),
            )
            for arm in ARMS
        },
        units=units,
        matched_counts=metrics(units),
    )


def metrics(units):
    n = len(units)
    trans = Counter(u["transition"] for u in units)
    hit = {a: sum(bool(u["hits"][a]) for u in units) for a in ARMS}
    diff = hit["context"] - hit["focal"]
    assert diff == trans["gain"] - trans["loss"] and sum(trans.values()) == n
    return dict(
        units=n,
        arm_hits=hit,
        paired={c: trans[c] for c in ("gain", "loss", "both", "neither")},
        context_minus_focal=diff,
        delta_fraction=diff / n if n else None,
    )


def summarize(rows):
    groups = {}
    for split in ("all", *prep.SPLITS):
        members = [r for r in rows if split == "all" or r["split"] == split]
        all_units = [u for r in members for u in r["units"]]
        arms = {
            a: dict(
                stops=Counter(r["arms"][a]["stop"] for r in members),
                empty=sum(r["arms"][a]["empty"] for r in members),
            )
            for a in ARMS
        }
        sides = {}
        for side in ("either", *prep.SIDES):
            us = [u for u in all_units if side == "either" or u["side"] == side]
            sides[side] = dict(
                all=metrics(us),
                attested=metrics([u for u in us if u["attested"]]),
                absent=metrics([u for u in us if not u["attested"]]),
                attested_outside_brackets=metrics(
                    [u for u in us if u["attested_outside_brackets"]]
                ),
            )
        groups[split] = dict(
            sources=len(members),
            sources_with_units=sum(bool(r["units"]) for r in members),
            changed_positions=sum(len(r["changed_positions"]) for r in members),
            arms=arms,
            by_cue_side=sides,
        )
    examples = {}
    for r in rows:
        for u in r["units"]:
            if u["transition"] in ("gain", "loss"):
                tag = ("attested_" if u["attested"] else "absent_") + u["transition"]
                if tag not in examples:
                    examples[tag] = dict(
                        id=r["id"],
                        component=r["component"],
                        source=r["source"],
                        split=r["split"],
                        context_png=r["arms"]["context"]["png"],
                        focal_png=r["arms"]["focal"]["png"],
                        **u,
                    )
    examples = {
        k: examples.get(k)
        for k in ("attested_gain", "attested_loss", "absent_gain", "absent_loss")
    }
    return groups, examples


def compute(native_sha, qwen_sha, assessment_sha):
    def bound(path, expected):
        assert native.file_hash(path) == expected, path.name
        return json.loads(path.read_bytes())

    frozen = bound(prep.OUTPUT / "inventory.json", INVENTORY_SHA)
    assert (
        native.file_hash(prep.PROTOCOL) == frozen["protocol_sha256"]
        and native.file_hash(prep.__file__) == frozen["code_sha256"]
    )
    ledger = prep.OUTPUT / "inventory.jsonl.gz"
    assert native.file_hash(ledger) == frozen["ledger_sha256"]
    public = bound(ASSESS / "packets.json", assessment_sha)
    assert (
        public["native_sha256"],
        public["qwen_sha256"],
        public["reservation_sha256"],
    ) == (native_sha, qwen_sha, prep.RESERVED_SHA)
    n = bound(prep.CENSUS / "freeze.json", native_sha)
    for k, v in n["files"].items():
        assert native.file_hash(prep.CENSUS / k) == v
    joint = bound(QWEN / "freeze.json", qwen_sha)
    assert (
        joint["bindings"][str((prep.CENSUS / "freeze.json").relative_to(prep.ROOT))]
        == native_sha
    )
    data.authenticate(QWEN / "freeze.json", qwen_sha)
    adjudication = ASSESS / "records.jsonl.gz"
    assert native.file_hash(adjudication) == public["records"]
    inventory = list(native.records(ledger))
    responses = list(native.records(adjudication))
    required = {r["id"] for r in inventory}
    refs = {}
    for split in prep.SPLITS:
        for ref in data.references(
            split, freeze_path=QWEN / "freeze.json", freeze_sha256=qwen_sha
        ):
            if ref.id in required:
                refs[ref.id] = ref
    assert refs.keys() == required
    scored = []
    with ZipFile(QWEN / "raw.zip") as raw:
        for src, r in zip(inventory, responses, strict=True):
            assert all(src[k] == r[k] for k in ("id", "component", "split", "source"))
            for arm in ARMS[:-1]:
                a = r["arms"][arm]
                call = raw.read(a["http_member"])
                if a["stop"] in ("cap", "eos"):
                    assert json.loads(call)["message"]["content"] == a["text"]
                assert native.H(a["text"].encode()) == a["utf8_sha256"]
            ref = refs[r["id"]]
            assert {e["target_text"] for e in ref.entries} == {
                e["text"] for e in r["references"]
            }
            scored.append(join_one(src, r["arms"], ref.entries))
    groups, examples = summarize(scored)
    out = prep.OUTPUT / "matched.jsonl.gz"
    prep.write_ledger(out, scored)
    prep.save_json(
        prep.OUTPUT / "result.json",
        dict(
            protocol_sha256=frozen["protocol_sha256"],
            inventory_sha256=INVENTORY_SHA,
            preparation_sha256=native.file_hash(data.RECEIPT),
            native_sha256=native_sha,
            qwen_sha256=qwen_sha,
            assessment_sha256=assessment_sha,
            assessment_records_sha256=public["records"],
            code_sha256=native.file_hash(__file__),
            matched_sha256=native.file_hash(out),
            groups=groups,
            first_examples=examples,
        ),
    )
    print(native.file_hash(prep.OUTPUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "qwen", "assessment"):
        p.add_argument("--" + arg + "-sha256", required=True)
    args = p.parse_args()
    compute(args.native_sha256, args.qwen_sha256, args.assessment_sha256)
