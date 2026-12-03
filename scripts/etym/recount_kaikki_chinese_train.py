"""Reopen raw TRAIN addresses and compare their visible text with the release."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from unicodedata import normalize

from scripts.etym import prepare_kaikki_chinese_senses as data


def normalized(value):
    return " ".join(normalize("NFC", value).split())


def gloss(sense):
    return next(normalized(s) for s in reversed(sense["glosses"]) if normalized(s))


def recount():
    receipt = json.loads(data.RECEIPT.read_bytes())
    files = receipt["files"]
    addresses = defaultdict(list)
    keys = json.loads((data.PUBLIC / "characters.json").read_bytes())
    with gzip.open(data.PUBLIC / "train.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            line_number, si, ei = r["loc"]
            addresses[line_number].append(
                (si, ei, r["head"], r["gloss"], r["example"], r["translation"])
            )
    with gzip.open(data.PUBLIC / "train.senses.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            for g, (line_number, si) in zip(
                r["candidates"], r["locators"], strict=True
            ):
                addresses[line_number].append((si, None, r["head"], g, None, None))
    if data.native.hashfile(data.DUMP) != receipt["compressed_sha256"]:
        raise ValueError("Source changed")
    digest = sha256()
    pairs = translations = inventory = 0
    with gzip.open(data.DUMP, "rb") as source:
        for n, raw in enumerate(source, 1):
            digest.update(raw)
            if n not in addresses:
                continue
            entry = json.loads(raw)
            for si, ei, head, g, example, translation in addresses.pop(n):
                sense = entry["senses"][si]
                assert entry["lang_code"] == "zh"
                assert [keys[c] for c in normalized(entry["word"])] == [
                    keys[c] for c in head
                ]
                assert gloss(sense) == g
                if ei is None:
                    inventory += 1
                    continue
                ex = sense["examples"][ei]
                assert ex["type"] == "example" and not ex.get("ref")
                assert normalized(ex["text"]) == example
                if translation is not None:
                    assert (
                        normalized(ex.get("translation") or ex["english"])
                        == translation
                    )
                    translations += 1
                pairs += 1
    assert not addresses and digest.hexdigest() == receipt["uncompressed_sha256"]
    counts = receipt["counts"]["train"]
    assert (pairs, translations, inventory) == (
        counts["links"],
        counts["translations"],
        counts["distinct_candidate_glosses"],
    )
    # Exercise only public TRAIN interfaces. Reconstruct each sense inventory and
    # verify every positive is in its exact pictured head's admissible inventory.
    inv = {r["head"]: set(r["candidates"]) for r in data.train_senses()}
    with_negative = 0
    loader_ids = set()
    for r in data.train():
        assert r["id"] not in loader_ids and r["gloss"] in inv[r["head"]]
        loader_ids.add(r["id"])
        with_negative += len(inv[r["head"]]) > 1
    assert (
        len(loader_ids) == pairs and with_negative == counts["examples_with_negatives"]
    )
    assert set(data.palette()) == set(data.readings())
    return dict(
        preparation_sha256=data.native.hashfile(data.RECEIPT),
        train_sha256=files["train.jsonl.gz"],
        raw_uncompressed_sha256=digest.hexdigest(),
        original_example_attachments=pairs,
        pictured_head_gloss_inventory_addresses=inventory,
        original_translations=translations,
        loader_unique_links=len(loader_ids),
        loader_heads=len(inv),
        links_with_other_gloss=with_negative,
        scope="Only retained TRAIN addresses decoded from the original edition. No held reference file opened.",
    )


if __name__ == "__main__":
    result = recount()
    out = data.PUBLIC / "train_address_recount.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
