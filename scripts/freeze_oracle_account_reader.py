"""Freeze native sign readings from both held collections before any target join."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch

from ilm.oracle_account_reader import Reader, VIEWS
from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/oracle_account_reading"
PRIVATE = ROOT / "artifacts/oracle_account_probabilities"
MODEL = ROOT / "models/oracle_account_reader"


def freeze(fit_sha):
    if data.hash_file(MODEL/"fit.json") != fit_sha:
        raise ValueError("Model seal mismatch")
    if (PUBLIC/"freeze.json").exists():
        raise FileExistsError(PUBLIC/"freeze.json")
    PUBLIC.mkdir(exist_ok=True,parents=True)
    PRIVATE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    reader = Reader.load(MODEL)
    restored = time.perf_counter() - start
    files = {}
    banks = {}
    counts = {}
    for split in ("heji","huadong"):
        rows = []
        zip_path = PRIVATE/(split+".zip")
        with ZipFile(zip_path.with_suffix(".part"), "w", allowZip64=True) as archive:
            for row in data.roster(split):
                views = {}
                for view in VIEWS:
                    raw = data.strip(row,view)
                    if sha256(raw).hexdigest() != row["sources"][view]:
                        raise ValueError("Source changed")
                    tic = time.perf_counter()
                    scores = reader.analyze(raw,view)
                    seconds = time.perf_counter() - tic
                    methods = {}
                    for method, scores_view in scores.items():
                        if not np.isfinite(scores_view).all() or not np.allclose(scores_view.sum(1),1,rtol=2e-12,atol=0):
                            raise ArithmeticError("Invalid posterior")
                        methods[method] = reader.summarize(scores_view)
                        out = BytesIO()
                        np.save(out,np.ascontiguousarray(scores_view,dtype="<f8"),allow_pickle=False)
                        archive.writestr(f'{row["id"]}/{view}/{method}.npy',out.getvalue())
                    views[view] = dict(source=row["sources"][view],methods=methods,seconds=seconds)
                rows.append(dict(id=row["id"],piece=row["piece"],views=views))
        zip_path.with_suffix(".part").replace(zip_path)
        banks[str(zip_path.relative_to(ROOT))] = data.hash_file(zip_path)
        name = split+".emissions.jsonl.gz"
        data.write_rows(PUBLIC/name,rows)
        files[name] = data.hash_file(PUBLIC/name)
        counts[split] = len(rows)
        print(split,len(rows),flush=True)
    fit = json.loads((MODEL/"fit.json").read_bytes())
    paths = [MODEL/"fit.json",Path(__file__).resolve()]
    paths.extend(ROOT/p for p in fit["bindings"])
    paths.extend(MODEL/name for name in fit["files"])
    result = dict(files=files,probabilities=banks,counts=counts,restore_seconds=restored,
                  total_seconds=time.perf_counter()-start,bindings={str(p.relative_to(ROOT)):data.hash_file(p) for p in paths})
    for p,expected in fit["bindings"].items():
        if result["bindings"][p] != expected:
            raise ValueError("Changed model dependency "+p)
    tmp = PUBLIC/"freeze.part"
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(PUBLIC/"freeze.json")
    print(data.hash_file(PUBLIC/"freeze.json"),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha",required=True)
    freeze(parser.parse_args().fit_sha)
