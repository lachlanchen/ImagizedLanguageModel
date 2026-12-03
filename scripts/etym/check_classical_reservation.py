"""Check old clause-image reuse and independently authenticate the reserved source pixels."""

import json
from hashlib import sha256
import gzip

from scripts.etym import prepare_duan_commentary as data
from scripts.etym.reserve_classical_evidence import OUT, REG, SALT
from scripts.run_duan_glyph_writer import held_prefixes, select_tiles


def verify():
    meta = json.loads((OUT / "reservation.json").read_bytes())
    for name, digest in meta["files"].items():
        if data.hashfile(OUT / name) != digest:
            raise ValueError("Reservation artifact changed")
    rows = list(data.read_rows(OUT / "sources.jsonl.gz"))
    families = [r["family"] for r in rows]
    if (
        len(set(families)) != len(rows)
        or sorted(families, key=lambda x: sha256((SALT + x).encode()).digest())
        != families
    ):
        raise ValueError("Duplicate family or wrong ordering")
    with gzip.open(OUT / "source_tiles.bin.gz", "rb") as f:
        bank = {sha256(b).hexdigest(): b for b in iter(lambda: f.read(1024), b"")}
    if set(bank) != {k for r in rows for k in r["head_keys"] + r["source_keys"]}:
        raise ValueError("Unaddressed or absent tile")
    counts = {}
    headsets = []
    for split in data.SPLITS:
        sources = list(held_prefixes(data._bound(split + ".sources.jsonl.gz")))
        heads = {e["char"] for e in sources}
        headsets.append(heads)
        if heads & {r["headword"] for r in rows}:
            raise ValueError("Prior retained head in reservation")
        tiles = select_tiles({i for e in sources for c in e["clauses"] for i in c})
        clauses = {tuple(tiles[i][0] for i in c) for e in sources for c in e["clauses"]}
        counts[split] = {
            "prior_distinct_clauses": len(clauses),
            "reserved_lemma_ink_repeats": sum(
                tuple(r["source_keys"]) in clauses for r in rows
            ),
        }
    head_text = set.union(*headsets)
    head_text.update(r["headword"] for r in rows)
    alphabet = set("".join(head_text))
    codes, bitmaps, *_ = data.make_palette(
        [{"pairs": [("".join(sorted(alphabet)), "")]}]
    )

    def key(h):
        if any(c not in codes for c in h):
            return None
        return tuple(sha256(bitmaps[codes[c]]).hexdigest() for c in h)

    prior = {key(h) for hs in headsets for h in hs}
    for r in rows:
        if key(r["headword"]) != tuple(r["head_keys"]):
            raise ValueError("Changed head pixels")
    return dict(
        reservation_sha256=data.hashfile(OUT / "reservation.json"),
        protocol_sha256=data.hashfile(REG),
        headwords=len(rows),
        visible_head_repeats_prior_duan=sum(
            tuple(r["head_keys"]) in prior for r in rows
        ),
        distinct_reserved_lemma_images=len({tuple(r["source_keys"]) for r in rows}),
        earlier_clause_overlap=counts,
        missing_attested_independent_evidence="retained by design; not inspected",
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
