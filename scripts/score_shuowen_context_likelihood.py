"""Score the recorded opening from authenticated target cells and frozen visual states."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_seal_gloss_data as old
from scripts.fit_seal_radical_writer import digest, encoded
from scripts.freeze_shuowen_context import MODES, OUT as NATIVE
from scripts.read_seal_in_context import candidate_cells


OUT = Path("references/evidence/shuowen_context_loss")


def summarize(rows):
    usable = [r for r in rows if r["keys"] is not None]
    if not usable:
        raise ValueError("No physical targets")
    usable.sort(key=lambda r: r["group"])
    n = len(usable)
    cells = sum(len(r["keys"]) for r in usable)
    inv = sum(r["unseen_cells"] for r in usable)
    tail = sum(r["tail_cells"] for r in usable)
    out = dict(available=n, enrolled=len(rows), body_cells=cells, unseen_cells=inv,
               unique_unseen=len({k for r in usable for k in r["unseen_keys"]}),
               unknown_tile_bits=8202 * inv, universal_only_cells=tail, universal_only_bits=8202*tail,
               exact_context_from_fit=sum(r["fit_context"] for r in rows),
               modes={})
    for mode in MODES:
        total = sum(r["scores"][mode]["bits"] for r in usable)
        out["modes"][mode] = dict(total_bits=total, bits_per_cell=total/cells, bits_per_family=total/n,
                                  empirical_support_plus_length_bits=total - 8202*tail,
                                  physical_exact=sum(r["scores"][mode]["physical"] for r in usable),
                                  literal_exact=sum(r["scores"][mode]["literal"] for r in usable),
                                  free_wordings_unseen=sum(r["scores"][mode]["free_unseen"] for r in usable))
    out["ordered_vs"] = {}
    for mode in ("image","exchanged","bag","context"):
        gains = np.array([r["scores"][mode]["bits"] - r["scores"]["ordered"]["bits"] for r in usable])
        rng = np.random.Generator(np.random.PCG64(20261222))
        draws = gains[rng.integers(n, size=(10000,n))].mean(axis=1)
        out["ordered_vs"][mode] = dict(mean_bits_saved=float(gains.mean()),
                                       interval=np.percentile(draws, [2.5,97.5]).tolist(),
                                       changed_free=sum(r["answer_pngs"][mode] != r["answer_pngs"]["ordered"]
                                                        for r in usable))
    return out


def main(pin):
    from ilm.shuowen_context_reader import Model
    from scripts.etym import shuowen_usage_data as data

    if OUT.exists():
        raise FileExistsError(OUT)
    if digest(NATIVE / "freeze.json") != pin:
        raise ValueError("Unexpected native release")
    model = Model.load()
    ink = Ink.load()
    old_rows = list(old.train())
    fit_words = {r["gloss"] for r in old_rows}
    observed = {ink.keys[c] for g in fit_words for c in g[:-1]}
    buckets = [set() for _ in range(4)]
    for word in fit_words:
        for i,ch in enumerate(word[:-1]):
            buckets[min(i,3)].add(ink.keys[ch])
    buckets = [bucket or observed for bucket in buckets]
    fit_contexts = {r["context"] for r in data.train()}
    all_rows, report = [], {}
    for split in ("dev","test"):
        sources = list(data.inputs(split))
        gold = data.references(split,pin)
        with gzip.open(NATIVE / (split+".emissions.jsonl.gz")) as stream:
            releases = [json.loads(line) for line in stream]
        results = []
        with ZipFile(NATIVE / (split+".pixels.zip")) as archive:
            for i,(src,g,row) in enumerate(zip(sources,gold,releases,strict=True)):
                if (any(src[k] != row[k] or g[k] != row[k] for k in ("id","group","ordinal","source","context"))
                        or row["donor_id"] != sources[(i+1)%len(sources)]["id"]
                        or archive.read(src["source"]+".jpg") != src["jpeg"]
                        or archive.read(src["context"]+".png") != src["context_png"]):
                    raise ValueError("Different source or intervention")
                target = g["target_png_bytes"]
                body = g["body_keys"]
                result = {k:row[k] for k in ("id","group","ordinal","source","context","split","donor_id")}
                result.update(target_png=g["target_png"], keys=None, missing=g["target_missing"],
                              fit_context=src["context"] in fit_contexts, scores={}, answer_pngs={})
                if target is not None:
                    if sha256(target).hexdigest() != g["target_png"] or candidate_cells(target,ink.keys["也"]) != body:
                        raise ValueError("Different physical target")
                    unseen = [k for k in body if k not in observed]
                    off_support = [k not in buckets[min(i,3)] for i,k in enumerate(body)]
                    result.update(keys=body, unseen_keys=sorted(set(unseen)), unseen_cells=len(unseen),
                                  tail_cells=sum(off_support))
                    for mode in MODES:
                        arm = row["arms"][mode]
                        visible = archive.read(arm["png"]+".png")
                        if (sha256(visible).hexdigest() != arm["png"]
                                or candidate_cells(visible,ink.keys["也"]) != arm["body_keys"]):
                            raise ValueError("Different physical free answer")
                        result["answer_pngs"][mode] = arm["png"]
                        details = model.score_details(arm["state"], body)
                        if not np.isclose(sum(details["glyph_bits"])+details["length_bits"], details["bits"],
                                          rtol=1e-13, atol=1e-10):
                            raise ValueError("Inconsistent word and whole loss")
                        for tail_only,b in zip(off_support,details["glyph_bits"],strict=True):
                            if tail_only != (b == 8202):
                                raise ValueError("Incorrect universal ink cost")
                        result["scores"][mode] = dict(bits=details["bits"], glyph_bits=details["glyph_bits"],
                                                      length_bits=details["length_bits"],
                                                      physical=arm["body_keys"] == body, literal=arm["gloss"] == g["gloss"],
                                                      free_unseen=arm["gloss"] not in fit_words)
                results.append(result)
        all_rows.extend(results)
        report[split] = summarize(results)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp) / OUT.name
        root.mkdir()
        ledger = root / "rows.jsonl.gz"
        ledger.write_bytes(gzip.compress(b"".join(encoded(r)+b"\n" for r in all_rows), mtime=0))
        receipt = dict(native_sha256=pin, splits=report, files={ledger.name:digest(ledger)},
                       bindings={k:digest(k) for k in ("references/shuowen_context_likelihood_protocol.md",
                                                       "scripts/score_shuowen_context_likelihood.py")})
        (root / "result.json").write_bytes(encoded(receipt)+b"\n")
        root.rename(OUT)
    print(digest(OUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze_sha256")
    main(parser.parse_args().freeze_sha256)
