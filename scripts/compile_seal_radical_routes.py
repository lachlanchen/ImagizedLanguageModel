"""Compile the observed, colliding and top singleton routes for exact MAP serving."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ilm.compact_seal_writer import Shortlist, compile_routes, verified_rows
from scripts.fit_seal_radical_writer import digest, encoded


def main():
    out = Path("models/seal_radical_serving")
    if out.exists():
        raise FileExistsError(out)
    start = perf_counter()
    clauses = Path("models/seal_radical_writer")
    if digest(clauses / "fit.json") != "af2b4d10d64bf4df46ff68de31f169893a96286cffcdb50f45c71af30592ed0b":
        raise ValueError("Changed fitted writer")
    rows,pin = verified_rows(clauses)
    routes = compile_routes(rows)
    compact = Shortlist(rows, routes)
    if len(compact.surfaces) != routes["retained_surfaces"]:
        raise ValueError("Build/read path mismatch")
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / out.name
        root.mkdir()
        raw = root / "routes.json.gz"
        raw.write_bytes(gzip.compress(encoded(routes), mtime=0))
        stats = {k: v for k, v in routes.items() if isinstance(v, int)}
        receipt = dict(clauses_sha256=pin, routes_sha256=digest(raw), retained_variable_routes=len(routes["routes"]),
                       **stats, seconds=perf_counter()-start, bindings={p:digest(p) for p in (
                           "references/seal_radical_serving_protocol.md","ilm/compact_seal_writer.py",
                           "scripts/compile_seal_radical_routes.py","models/seal_radical_writer/fit.json")})
        (root / "index.json").write_bytes(encoded(receipt)+b"\n")
        root.rename(out)
    print(json.dumps(receipt), digest(out / "index.json"))


if __name__ == "__main__":
    main()
