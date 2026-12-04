"""Export the anonymous empirical radical/wording contingency tables from frozen support rows."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path


def main():
    root = Path("references/evidence")
    source = root / "seal_radical_support/rows.jsonl.gz"
    raw = source.read_bytes()
    pin = sha256(raw).hexdigest()
    if pin != "ea5eb4917ed11da8790b795818aefd43bfd591c5ad4aba674cdce52f85085713":
        raise ValueError("Changed scored rows")
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    def symbols(field):
        return {k: i for i, k in enumerate(sorted({row[field] for row in rows}))}
    radicals, wordings = symbols("gold_radical"), symbols("gold")
    tables = {}
    for split in ("dev", "test"):
        counts = Counter((radicals[r["gold_radical"]], wordings[r["gold"]]) for r in rows if r["split"] == split)
        tables[split] = [[r, g, n] for (r, g), n in sorted(counts.items())]
    out = root / "seal_radical_ceiling/counts.json"
    out.parent.mkdir(exist_ok=True)
    payload = json.dumps(dict(source_sha256=pin, fields=["radical_id", "wording_id", "count"], splits=tables),
                         separators=(",", ":")).encode() + b"\n"
    if out.exists() and out.read_bytes() != payload:
        raise ValueError("Existing different count release")
    out.write_bytes(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
