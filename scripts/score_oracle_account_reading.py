"""Independently score the sealed Heji and Huadong sign posteriors and native output."""
from collections import Counter, defaultdict
import argparse
import gzip
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.audit_oracle_account_roster import BANK, EDITION, OUT, ROOT, VIEWS, hashfile, sha

EMISSION = Path("references/evidence/oracle_account_reading")
MODEL = Path("models/oracle_account_reader")
PROBS = Path("artifacts/oracle_account_probabilities")
METHODS = ("optical", "context", "bag", "reverse")
SPLITS = ("heji", "huadong")
ROSTER_PIN = "c2681074a9221b8ff4a7b3d6c4944f45ccf31aafb74d58f1223dbe74fda6e45e"


def rows(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def save(name, obj):
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    return hashfile(path)


def bind(root, mapping):
    for rel, pin in mapping.items():
        assert hashfile(root / rel) == pin, rel


def authenticate(pin):
    receipt = EMISSION / "freeze.json"
    assert hashfile(receipt) == pin
    frozen = json.loads(receipt.read_bytes())
    bind(Path("."), frozen["bindings"])
    bind(EMISSION, frozen["files"])
    assert set(frozen["probabilities"]) == {str(PROBS / (s+".zip")) for s in SPLITS}
    bind(Path("."), frozen["probabilities"])
    assert hashfile(OUT / "roster.json") == ROSTER_PIN
    prep = json.loads((ROOT / "preparation.json").read_bytes())
    assert hashfile(ROOT / "preparation.json") == json.loads((OUT / "roster.json").read_bytes())["data_sha256"]
    bind(ROOT, prep["files"])
    fit = json.loads((MODEL / "fit.json").read_bytes())
    bind(MODEL, fit["files"])
    bind(Path("."), fit["bindings"])
    for path in (MODEL/"fit.json", ROOT/"preparation.json"):
        assert frozen["bindings"].get(str(path)) == hashfile(path)
    entries = json.loads(gzip.decompress((MODEL/"labels.json.gz").read_bytes()))
    labels = np.array([r["id"] for r in entries], dtype=object)
    assert labels.tolist() == sorted(set(labels))
    releases = {}
    for split in SPLITS:
        filename = split+".emissions.jsonl.gz"
        assert filename in frozen["files"]
        native = rows(EMISSION / filename)
        inputs = rows(ROOT / (split+".sources.jsonl.gz"))
        keyset = set()
        with ZipFile(PROBS / (split+".zip")) as archive:
            for record, source in zip(native, inputs, strict=True):
                assert (record["id"], record["piece"]) == (source["id"], source["piece"])
                assert set(record["views"]) == set(VIEWS)
                for view in VIEWS:
                    arm = record["views"][view]
                    assert arm["source"] == source["sources"][view]
                    assert set(arm["methods"]) == set(METHODS)
                    for method, produced in arm["methods"].items():
                        key = f"{source['id']}/{view}/{method}.npy"
                        keyset.add(key)
                        dist = np.load(io.BytesIO(archive.read(key)), allow_pickle=False)
                        assert dist.shape == (len(source["cells"]), len(labels)) and dist.dtype == np.dtype("<f8")
                        assert sha(dist.tobytes(order="C")) == produced["digest"]
                        assert (dist >= 0).all() and np.allclose(dist.sum(axis=1), 1., rtol=0., atol=2e-12)
                        best = dist.argmax(axis=1)
                        assert labels[best].tolist() == produced["ids"]
                        assert np.array_equal(dist[np.arange(len(best)),best], produced["confidence"])
            assert keyset == set(archive.namelist()) and len(keyset) == len(archive.namelist())
        releases[split] = list(zip(inputs, native, strict=True))
    return releases, labels, frozen


def edition_join(releases):
    need = {s["id"] for release in releases.values() for s,_ in release}
    joined = {}
    for p in json.loads(EDITION.read_bytes()):
        for i,g in enumerate(p["RecordUtilSentenceGroupVoList"] or []):
            ID = f"{p['RubbingName']}/{i}"
            if ID in need:
                occurrences = sorted(g["RecordUtilOracleCharVoList"] or [],key=lambda c:c.get("OrderNumber",0))
                joined[ID] = [(c.get("OrderNumber",0),c.get("Label") or None) for c in occurrences]
    assert set(joined) == need
    return joined


def compare_pieces(piece_counts):
    ids = sorted(piece_counts)
    rates = np.array([[sum(x[m] for x in piece_counts[k]) / sum(x["n"] for x in piece_counts[k])
                       for m in METHODS] for k in ids])
    # One piece is the resampling unit. Keep all arms paired and the same eligible sites.
    rng = np.random.Generator(np.random.PCG64(20261205))
    sample = rng.integers(0, len(ids), size=(10000, len(ids)), dtype=np.int64)
    result = {}
    for name in ("optical","bag","reverse"):
        difference = rates[:,1] - rates[:,METHODS.index(name)]
        draws = difference[sample].mean(axis=1)
        result[name] = dict(mean=float(difference.mean()), ci95=np.quantile(draws,[.025,.975]).tolist(),
                            pieces=len(ids), positive_lower=bool(np.quantile(draws,.025)>0))
    return dict(equal_piece_accuracy=dict(zip(METHODS,rates.mean(axis=0).tolist())),context_minus=result)


def specimens(name, src, view, bank):
    start = src["start"]
    cells = bank[start:start+len(src["cells"])]
    pixels = cells.transpose(1,0,2).reshape(64,-1)
    directory = OUT/"specimens"
    directory.mkdir(exist_ok=True)
    path = directory/(name+".png")
    Image.fromarray(pixels).save(path,format="PNG",compress_level=1)
    assert hashfile(path) == src["sources"][view]
    return str(path)


def aggregate(split, cases, targets, labels, transcripts):
    label_index = {l:i for i,l in enumerate(labels)}
    results, joined = {}, []
    banks = {v:np.load(BANK/(v+".npy"),mmap_mode="r") for v in VIEWS}
    with ZipFile(PROBS/(split+".zip")) as archive:
        for view in VIEWS:
            cc, stats = Counter(), {m:Counter() for m in METHODS}
            pc, examples, breakdown = defaultdict(list), {}, defaultdict(Counter)
            for source, record in cases:
                ident = source["id"]
                occurrences = targets[ident]
                cells = source["cells"]
                assert [order for order,_ in occurrences] == [c["order"] for c in cells]
                gold = [l for _,l in occurrences]
                present = [bool(c[view]) for c in cells]
                valid = [i for i,l in enumerate(gold) if present[i] and l]
                strict = all(present) and all(gold)
                complete = bool(all(gold))
                stratum = "incomplete_edition_labels" if not complete else (
                    "seen_complete_transcript" if tuple(gold) in transcripts else "unseen_complete_transcript")
                cc.update(total_sites=len(cells), pictured=sum(present), labelled=sum(bool(l) for l in gold),
                          eligible=len(valid),unlabelled_pictured=sum(present[i] and not l for i,l in enumerate(gold)),
                          unlabelled_missing=sum(not present[i] and not l for i,l in enumerate(gold)),
                          labelled_missing=sum(not present[i] and bool(l) for i,l in enumerate(gold)),
                          eligible_supported=sum(gold[i] in label_index for i in valid),
                          eligible_oov=sum(gold[i] not in label_index for i in valid),
                          all_labelled_lines=int(complete), all_labelled_pictured_lines=int(strict), lines=1)
                b = breakdown[stratum]
                b.update(lines=1,eligible=len(valid),all_labelled_pictured_lines=int(strict))
                count = {"n":len(valid)}
                item = dict(id=ident,piece=source["piece"],view=view,source=source["sources"][view],edition=gold,
                            pictured=present,transcript=stratum,methods={})
                for m in METHODS:
                    arm = record["views"][view]["methods"][m]
                    pred = arm["ids"]
                    hits = sum(pred[i]==gold[i] for i in valid)
                    whole = pred==gold
                    count[m] = hits
                    b[m+"_sites"] += hits
                    b[m+"_whole_fully_pictured"] += int(strict and whole)
                    vals = np.load(io.BytesIO(archive.read(f"{ident}/{view}/{m}.npy")),allow_pickle=False)
                    masses = [float(vals[i,label_index[l]]) if l in label_index else (0. if l else None)
                              for i,l in enumerate(gold)]
                    addressed = [masses[i] for i in valid if gold[i] in label_index]
                    ss = stats[m]
                    ss.update(correct=hits, whole_fully_pictured=int(strict and whole),
                              whole_all_labelled=int(complete and whole),
                              p_sum=math.fsum(addressed),
                              supported_zero=sum(p == 0 for p in addressed),
                              finite_nll_sum=-math.fsum(math.log(p) for p in addressed if p>0))
                    item["methods"][m] = dict(ids=pred,edition_mass=masses,posterior_sha256=arm["digest"])
                if valid:
                    pc[source["piece"]].append(count)
                ctx, opt = (item["methods"][m]["ids"] for m in ("context","optical"))
                for i in valid:
                    if (ctx[i]==gold[i]) == (opt[i]==gold[i]):
                        continue
                    kind = "gain" if ctx[i]==gold[i] else "loss"
                    if kind not in examples:
                        examples[kind] = dict(id=ident,position=i,order=cells[i]["order"],gold=gold[i],
                                              predictions={m:item["methods"][m]["ids"][i] for m in METHODS},
                                              strip=specimens(f"{split}-{view}-{kind}",source,view,banks[view]))
                joined.append(item)
            for ss in stats.values():
                ss["mean_attached_mass_supported"] = ss["p_sum"]/cc["eligible_supported"]
                ss["mean_nll_supported_nats"] = None if ss["supported_zero"] else ss["finite_nll_sum"]/cc["eligible_supported"]
            results[view] = dict(counts=dict(cc), methods=stats,by_transcript=breakdown,
                                 first_context_vs_optical=examples, **compare_pieces(pc))
    return results, joined


def score(pin):
    releases, labels, freeze = authenticate(pin)
    # Both cohorts, views, conditions, arrays and addresses have passed before any held label access.
    targets = edition_join(releases)
    transcripts = {tuple(l for l,c in r["labels"]) for r in rows(ROOT/"fit.jsonl.gz") if all(l for l,c in r["labels"])}
    report, files = {}, {}
    for split in SPLITS:
        report[split], joined = aggregate(split,releases[split],targets,labels,transcripts)
        name = split+".judgments.jsonl.gz"
        payload = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in joined)
        (OUT/name).write_bytes(gzip.compress(payload.encode(),mtime=0))
        files[name] = hashfile(OUT/name)
    passed = all(report["huadong"][v]["context_minus"][m]["positive_lower"] for v in VIEWS for m in ("optical","bag"))
    save("result.json",dict(freeze_sha256=pin,roster_sha256=ROSTER_PIN,code_sha256=hashfile(Path(__file__)),
                            passed=passed,files=files,splits=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha256",help="Externally supplied joint source-only release digest")
    score(parser.parse_args().sha256)
