"""Trace optical pattern coverage and physical validity of fitted copy addresses."""
from zipfile import ZipFile

from ilm.visual_lm.clause_split import ClauseSplitter, copy_address
from scripts.evaluate_visual_clause_split import (
    EVIDENCE, MODEL, ROOT, WORK, check, digest, file_hash, groups_from_png, load, write_json,
)


def main():
    dest = EVIDENCE / "address_coverage.json"
    if dest.exists():
        raise FileExistsError(dest)
    model = ClauseSplitter(MODEL, "referent")
    bindings = []
    for (left, width, right), keys in model.tables.items():
        for pattern, options in keys.items():
            for order, stable, action, support, denom in options:
                addr = next((v for v in action if isinstance(v, dict)), None)
                if addr:
                    bindings.append((left, width, right, pattern, order, stable, action, addr))
    cases = []
    example = None
    inputs = load(WORK / "inputs.json")
    pred = load(WORK / "ledger.json")
    check(WORK / "ledger.json", load(WORK / "prediction_freeze.json")["files"]["ledger.json"])
    with ZipFile(WORK / "inputs.zip") as archive:
        for src, ledger in zip(inputs, pred, strict=True):
            blob = archive.read(src["member"])
            assert src["case"] == ledger["case"] and digest(blob) == ledger["source_png"]
            words, = groups_from_png(blob)
            hashes = tuple(bytes.fromhex(digest(w)) for w in words)
            n = len(words)
            matched = applicable = 0
            best = None
            for l, width, r, pattern, order, stable, action, addr in bindings:
                for i in range(3, n - width - 2):
                    if (hashes[i-l:i], hashes[i:i+width], hashes[i+width:i+width+r]) != pattern:
                        continue
                    matched += 1
                    if copy_address(addr, i) is None or n - width + len(action) - 2 + addr["width"] > 100:
                        continue
                    applicable += 1
                    rank = (*order, i, stable)
                    if best is None or rank < best:
                        best = rank
            meta = ledger["arms"]["referent"]["metadata"]
            chosen = meta.get("copy_span") is not None
            if chosen and not applicable:
                raise AssertionError("Selected address missing from recount")
            if applicable and not chosen and example is None:
                from fractions import Fraction
                widths = next(((len(l)+len(old)+len(r), min(len(l),len(r)))
                               for table in model.tables.values() for (l,old,r), options in table.items()
                               if any(digest(s.encode()) == meta["operation"] for _,s,*_ in options)), None)
                assert widths
                selected = (-widths[0], -widths[1], -Fraction(meta["support"], meta["denominator"]),
                            -meta["support"], 0, meta["splice"])
                example = dict(case=src["case"], selected_rank=list(map(str, selected)),
                               best_bound_rank=list(map(str, best[:-1])), selected_operation=meta["operation"],
                               bound_operation=digest(best[-1].encode()))
            cases.append(dict(case=src["case"], matched=matched, applicable=applicable, selected=chosen))
    counts = {k: sum(bool(row[k]) for row in cases) for k in ("matched","applicable","selected")}
    write_json(dest, dict(protocol=file_hash(ROOT / "references/visual_clause_address_coverage_protocol.md"),
                          weights=file_hash(MODEL / "operations.zip"), bound_rules=len(bindings),
                          cases=len(cases), source_counts=counts, first_lost=example, per_case=cases))


if __name__ == "__main__":
    main()
