"""Compare the frozen glyph-position and whole-clause laws on the original 692 pairs."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ilm.shuowen_context_reader import Model
from scripts.etym.shuowen_usage_reference_ink import attach_ink
from scripts.fit_seal_radical_writer import digest, encoded
from scripts.match_seal_openings import compare


EVIDENCE = Path("references/evidence")
OUT = EVIDENCE / "shuowen_open_choice"
POINTS = {"intact":1., "tie":.5, "exchanged":0.}
LABELS = {1:"intact",0:"tie",-1:"exchanged"}
PINS = {
    EVIDENCE/"seal_radical_choice/result.json":"fbf30c28bb76c268b3adda5f0614434c80555367e1ddb4174dbab9afac8497d8",
    EVIDENCE/"seal_radical_reading/freeze.json":"f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c",
    EVIDENCE/"shuowen_usage_data/preparation.json":"55e4002c9622b7109d8a0ed2d3ba367759e34e8908829f30ced46955a7eaa2a1",
    Path("models/shuowen_context_reader/fit.json"):"eb10ea69b055152a88151b9dcec25b1dcf2ed602bf91b6f5707cfa1645ed20d5",
}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path) as stream:
        return [json.loads(line) for line in stream]


def subset(values):
    counts = Counter(r["decision"] for r in values)
    return dict(n=len(values),correct=counts["intact"],tied=counts["tie"],wrong=counts["exchanged"])


def summarize(values):
    transitions = Counter((r["original"],r["decision"]) for r in values)
    delta = np.array([POINTS[r["decision"]] - POINTS[r["original"]] for r in values])
    rng = np.random.Generator(np.random.PCG64(20261224))
    interval = np.percentile(delta[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1), [2.5,97.5])
    return dict(**subset(values), gain=float(delta.mean()),interval=interval.tolist(),
                transitions={a:{b:transitions[a,b] for b in POINTS} for a in POINTS},
                old_ties=subset([r for r in values if r["original"]=="tie"]),
                both_seen=subset([r for r in values if not r["contains_unseen"]]),
                contains_unseen=subset([r for r in values if r["contains_unseen"]]),
                same_radical=subset([r for r in values if r["same_radical"]]),
                unrenderable=sum(r["missing"] for r in values))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    for path,pin in PINS.items():
        if digest(path) != pin:
            raise ValueError("Changed release " + str(path))
    older = EVIDENCE/"seal_radical_choice"
    native = EVIDENCE/"seal_radical_reading"
    ledger = older/"pairs.jsonl.gz"
    if digest(ledger) != read(older/"result.json")["files"][ledger.name]:
        raise ValueError("Changed pair roster")
    pairs = [r for r in rows(ledger) if r["selection"]=="all"]
    fit = Model.load()
    release = read(native/"freeze.json")
    if release["radicals"] != fit.radicals:
        raise ValueError("Different radical order")
    wording = {g:{"gloss":g} for r in pairs for g in r["glosses"]}
    attach_ink(list(wording.values()), read(EVIDENCE/"shuowen_usage_data/preparation.json"))
    result, cases = {}, []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp)/OUT.name
        root.mkdir()
        for split in ("dev","test"):
            raw = native/(split+".emissions.jsonl.gz")
            if digest(raw) != release["files"][raw.name]:
                raise ValueError("Different source probabilities")
            source = {r["id"]:r for r in rows(raw)}
            batch, example = [], set()
            seen_ids = set()
            with ZipFile(native/(split+".pixels.zip")) as archive:
                for p in (p for p in pairs if p["split"]==split):
                    ids, words = p["ids"],p["glosses"]
                    if len(set(ids))!=2 or set(ids)&seen_ids or [source[i]["source"] for i in ids]!=p["sources"]:
                        raise ValueError("Mismatched pairing")
                    seen_ids.update(ids)
                    targets = [wording[g] for g in words]
                    row = {k:p[k] for k in ("ids","sources","heads","glosses","same_radical","contains_unseen")}
                    row.update(split=split,original=LABELS[p["arms"]["radical"]["decision"]],
                               target_png=[t["target_png"] for t in targets],
                               missing=any(t["target_png"] is None for t in targets))
                    if row["missing"]:
                        row.update(decision="tie",bits=None)
                    else:
                        states = [dict(mode="image",q=source[i]["q"],context_keys=[],source_status="ok",
                                       context_status="unused") for i in ids]
                        comparison,detail = compare(fit,states,[t["body_keys"] for t in targets])
                        row.update(comparison)
                        differences = []
                        for j,sign in ((0,-1),(1,1)):
                            differences.extend(sign*(a-b) for a,b in
                                               zip(detail[0][j]["glyph_bits"],detail[1][j]["glyph_bits"],strict=True))
                        m = math.fsum(differences)
                        decision = "tie" if abs(m)<=1e-10 else ("intact" if m>0 else "exchanged")
                        if decision != row["decision"]:
                            raise ValueError("Common-cost cancellation changed an assignment")
                        if row["decision"] in ("intact","exchanged") and row["decision"] not in example:
                            example.add(row["decision"])
                            tag = "correct" if row["decision"]=="intact" else "incorrect"
                            dest = root / "examples" / split / tag
                            dest.mkdir(parents=True)
                            for j,(key,t) in enumerate(zip(row["sources"],targets),1):
                                jpg=archive.read(key+".jpg")
                                if sha256(jpg).hexdigest()!=key:
                                    raise ValueError("Different original JPEG")
                                (dest/f"seal{j}.jpg").write_bytes(jpg)
                                (dest/f"opening{j}.png").write_bytes(t["target_png_bytes"])
                            (dest/"assignment.json").write_bytes(encoded(row)+b"\n")
                    batch.append(row)
            if len(batch) != {"dev":339,"test":353}[split]:
                raise ValueError("Incomplete split")
            cases.extend(batch)
            result[split] = summarize(batch)
        output=root/"pairs.jsonl.gz"
        output.write_bytes(gzip.compress(b"".join(encoded(r)+b"\n" for r in cases),mtime=0))
        files={str(p.relative_to(root)):digest(p) for p in root.rglob("*") if p.is_file()}
        (root/"result.json").write_bytes(encoded(dict(splits=result,files=files,
                bindings={str(p):pin for p,pin in PINS.items()} | {str(p):digest(p) for p in (
                    "references/shuowen_open_choice_replay_protocol.md","scripts/match_seal_openings.py",
                    "scripts/replay_shuowen_open_choices.py")}, retrospective=True))+b"\n")
        root.rename(OUT)
    print(digest(OUT/"result.json"),json.dumps(result))


if __name__ == "__main__":
    main()
