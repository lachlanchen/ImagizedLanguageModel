"""Fit the registered coordination endpoint on hash-selected prepared train families."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic
from zipfile import ZipFile
import gzip
import json
import os
import resource
import subprocess

from ilm.visual_lm.coordination_endpoint import (
    CoordinationEndpointWriter,
    Word,
    supervision,
)
from scripts import census_discofuse_copy_spans as census
from scripts.etym.audit_discourse_coverage import (
    line,
    packed,
    read,
    require,
    save,
    sha,
    split,
)
from scripts.etym.prepare_opening_choice import normalized
from scripts.train_visual_clause_splice import band_case

ROOT = census.ROOT
OUT = ROOT / "references/evidence/coordination_endpoint"
MODEL = ROOT / "models/visual_coordination_endpoint/model.pkl"
REG = ROOT / "references/visual_coordination_endpoint_protocol.md"
RAW = ROOT / "data/discofuse/wikipedia.zip"


def resources():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    cap = (cg / "memory.max").read_text().strip()
    require(
        cap != "max" and int(cap) <= 4 << 30 and len(os.sched_getaffinity(0)) == 1,
        "Use the registered one-core, 4 GiB cgroup",
    )
    return dict(
        memory_max=int(cap),
        swap_max=(cg / "memory.swap.max").read_text().strip(),
        cgroup_peak=int((cg / "memory.peak").read_text()),
        rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        affinity=sorted(os.sched_getaffinity(0)),
        pid=os.getpid(),
    )


def fit():
    start = monotonic()
    resources()
    assert not MODEL.exists() and not (OUT / "fit.json").exists()
    registered = subprocess.check_output(
        ["git", "show", "8c7ec0a2:references/visual_coordination_endpoint_protocol.md"],
        cwd=ROOT,
    )
    require(REG.read_bytes() == registered, "Registration drift")
    manifest, bindings, catalog, pixels, _, (period, _, _) = census.files_and_catalog()
    require(sha(RAW) == manifest["archive_sha256"], "DiscoFuse archive changed")
    band, band_text, _ = band_case()
    band_keys = tuple(Word.read(w).key for w in band)
    band_norm = normalized(band_text).hex()

    @lru_cache(None)
    def token(i):
        return Word.read(b"".join(pixels[g] for g in catalog[i]))

    pages, types = [], Counter()
    admitted = sha256()
    skipped_band = []
    OUT.mkdir(exist_ok=True, parents=True)
    model_dir = MODEL.parent
    model_dir.mkdir(exist_ok=True, parents=True)
    train_info = manifest["splits"]["train"]
    with ZipFile(RAW) as archive, archive.open(train_info["member"]) as raw, (
        census.DATA / "train.jsonl"
    ).open("rb") as stream, gzip.open(
        census.DATA / "train.locators.jsonl.gz"
    ) as locs, packed(OUT / "train.ids.jsonl.gz") as ledger:
        for i, (record, location) in enumerate(zip(stream, locs, strict=True)):
            if sha256(f"coord-end-v1/{i}".encode("ascii")).digest()[0] >= 16:
                continue
            row, loc = json.loads(record), json.loads(location)
            require(loc[0] == row["id"] == i, "Family address mismatch")
            words = tuple(map(token, row["src"]))
            if (
                i == 33075
                or loc[5] == band_norm
                or tuple(w.key for w in words) == band_keys
            ):
                skipped_band.append(i)
                continue
            raw.seek(loc[2])
            source_row = raw.read(loc[3])
            require(
                sha256(source_row).hexdigest() == loc[4], "Training row hash mismatch"
            )
            kind = split(source_row)[4]
            label = supervision(row["src"], *row["groups"], period, kind)
            pages.append((words, label))
            types[kind] += 1
            entry = line([i, loc[1], loc[4], kind, label])
            ledger.write(entry)
            admitted.update(entry)
        require(
            i + 1 == manifest["train_pairs"] == 1000000, "Incomplete sampling frame"
        )
    prep = monotonic() - start
    print(f"Prepared {len(pages)} sampled training families in {prep:.1f}s", flush=True)
    dot = b"".join(pixels[g] for g in catalog[period])
    # The known band is only a save/restore witness, separate from training.
    del catalog, pixels
    token.cache_clear()
    print("Fitting source-only location and endpoint logits", flush=True)
    writer = CoordinationEndpointWriter.fit(pages, dot)
    fit_seconds = monotonic() - start - prep
    save_start = monotonic()
    before = writer.plan(band)
    writer.save(MODEL)
    restored = CoordinationEndpointWriter.load(MODEL)
    require(restored.plan(band) == before, "Checkpoint replay mismatch")
    stats = dict(
        registration_sha256=sha(REG),
        manifest_sha256=census.MANIFEST_SHA,
        train_archive_sha256=manifest["archive_sha256"],
        bindings=bindings,
        training_ids_sha256=sha(OUT / "train.ids.jsonl.gz"),
        admitted_digest=admitted.hexdigest(),
        training_types=types,
        hash_selected=len(pages) + len(skipped_band),
        band_exclusions=skipped_band,
        model_sha256=sha(MODEL),
        metadata=writer.metadata,
        band_plan=before,
        preparation_seconds=prep,
        fit_seconds=fit_seconds,
        save_reload_seconds=monotonic() - save_start,
        resources=resources(),
        code={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "ilm/visual_lm/coordination_endpoint.py",
            ]
        },
        attribution=manifest["attribution"],
    )
    save(OUT / "fit.json", stats)
    print(json.dumps(writer.metadata), flush=True)


if __name__ == "__main__":
    fit()
