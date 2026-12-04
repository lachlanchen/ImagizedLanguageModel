"""Authenticate both seal-reader archives and restore the first held JPEG in each."""

import argparse
import base64
from functools import lru_cache
import gzip
from hashlib import sha256
from html.parser import HTMLParser
from importlib.metadata import distribution
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import struct
import site
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import zlib

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from ilm.seal_gloss import canonical
from scripts.etym import shuowen_codh_source as codh
from scripts.etym.build_glyphs import evobc_one

ROOT = codh.ROOT
RELEASE = ROOT / "references/evidence/shuowen_seal_gloss"
MODEL = Path("models/seal_gloss_reader")
CODE = tuple(
    map(
        Path,
        (
            "ilm/__init__.py",
            "ilm/seal_gloss.py",
            "ilm/seal_gloss_reader.py",
            "scripts/read_seal_gloss.py",
        ),
    )
)
ATLAS = ROOT / "datasets/ilm_etym/glyphs/evobc_seal.parquet"
HF_COMMIT = "c5d67d2bd951f9ae410ef0f1ff42c073e550720f"
HF_URL = (
    f"https://huggingface.co/datasets/HaisuGuan/EVOBC/resolve/{HF_COMMIT}/Data-EN.zip"
)
CENTRAL_OFFSET = 5047852660
ZIP_BYTES = 5104755422
CENTRAL_SHA = "1ed13457c4c0e84aed5532db2168001367c0adf1379a85a998226560e899eedd"
HF_LFS_SHA = "c241a53b4409be003d85a1ad6685a5bed64402a5d79f23d44f219d2869cb3c72"
CACHE = ROOT / "artifacts/seal_gloss_cli_replay"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def content_info(path):
    return {"sha256": codh.file_hash(path), "bytes": path.stat().st_size}


def rows(path):
    with gzip.open(path, "rb") as stream:
        yield from map(json.loads, stream)


def authenticate(path, expected):
    require(codh.file_hash(path) == expected, str(path))
    release = json.loads(path.read_bytes())
    for root, key in ((path.parent, "files"), (ROOT, "bindings")):
        for name, checksum in release[key].items():
            require(codh.file_hash(root / name) == checksum, name)
    return release


def atlas_bits():
    return {
        r["glyph_id"]: r["bits"]
        for batch in pq.ParquetFile(ATLAS).iter_batches(columns=["glyph_id", "bits"])
        for r in batch.to_pylist()
    }


def bmp_png(bits):
    a = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(64, 64)
    out = BytesIO()
    Image.fromarray((1 - a) * 255).save(out, format="PNG")
    return out.getvalue()


def check_archives(bits):
    first = {}
    output = {}
    with codh.crop_archive() as load:

        @lru_cache(maxsize=5000)
        def witness(ref):
            return bmp_png(bits[ref]) if ref.startswith("evobc:") else load(ref)

        for split in ("dev", "test"):
            members = set()
            checks = {
                "source_jpegs": 0,
                "atlas_answer_addresses": 0,
                "codh_answer_addresses": 0,
                "without_witness": 0,
            }
            source_roster = (
                ROOT
                / "references/evidence/shuowen_seal_gloss_data"
                / f"{split}.sources.jsonl.gz"
            )
            originals = list(rows(source_roster))
            ledger = list(rows(RELEASE / f"{split}.emissions.jsonl.gz"))
            require(len(ledger) == len(originals), split)
            with ZipFile(RELEASE / f"{split}.pixels.zip") as z:
                for case, original in zip(ledger, originals):
                    require(
                        (case["id"], case["source"])
                        == (original["id"], original["source"]),
                        case["id"],
                    )
                    src = load(case["id"])
                    name = case["source"] + ".jpg"
                    require(sha(src) == case["source"] and src == z.read(name), name)
                    members.add(name)
                    checks["source_jpegs"] += 1
                    for arm in case["arms"].values():
                        ref = arm["ref"]
                        digest = arm["ref_image"]
                        if ref is None:
                            require(digest is None, case["id"])
                            checks["without_witness"] += 1
                            continue
                        is_atlas = ref.startswith("evobc:")
                        name = digest + (".png" if is_atlas else ".jpg")
                        raw = witness(ref)
                        require(sha(raw) == digest and raw == z.read(name), ref)
                        checks[
                            "atlas_answer_addresses"
                            if is_atlas
                            else "codh_answer_addresses"
                        ] += 1
                        members.add(name)
                require(
                    len(z.namelist()) == len(members) and members == set(z.namelist()),
                    split,
                )
            first[split] = ledger[0]
            output[split] = {**checks, "distinct_archive_members": len(members)}
    return first, output


def read_range(start, end):
    import requests

    name = f"{start}-{end}"
    response = requests.get(
        HF_URL + "?segment=" + name, headers={"Range": f"bytes={name}"}, timeout=90
    )
    require(
        response.status_code == 206
        and response.headers.get("Content-Range") == f"bytes {start}-{end}/{ZIP_BYTES}",
        name,
    )
    require(
        any(
            r.headers.get("x-linked-etag", "").strip('"') == HF_LFS_SHA
            for r in response.history
        ),
        "EVOBC publisher LFS pin",
    )
    return response.content


def original_atlas(ids, bits):
    CACHE.mkdir(parents=True, exist_ok=True)
    central = CACHE / "evobc-central.bin"
    if not central.is_file():
        central.write_bytes(read_range(CENTRAL_OFFSET, ZIP_BYTES - 1))
    require(codh.file_hash(central) == CENTRAL_SHA, "EVOBC directory")
    checked = {}
    with ZipFile(central) as directory:
        for member in directory.infolist():
            ref = "evobc:" + Path(member.filename).name
            if ref not in ids or not member.filename.startswith("Data-EN/EVOBC/"):
                continue
            require(ref not in checked and member.compress_type == 8, ref)
            start = CENTRAL_OFFSET + member.header_offset
            destination = CACHE / Path(member.filename).name
            if not destination.is_file():
                raw = read_range(start, start + member.compress_size + 2047)
                require(raw.startswith(b"PK\x03\x04"), ref)
                n, e = struct.unpack_from("<HH", raw, 26)
                require(raw[30 : 30 + n].decode() == member.filename, ref)
                offset = 30 + n + e
                destination.write_bytes(
                    zlib.decompress(raw[offset : offset + member.compress_size], -15)
                )
            raw = destination.read_bytes()
            require(len(raw) == member.file_size and zlib.crc32(raw) == member.CRC, ref)
            require(evobc_one(destination) == bits[ref], ref)
            checked[ref] = {
                "member": member.filename,
                "header_offset": start,
                "member_crc32": f"{member.CRC:08x}",
                "publisher_image": content_info(destination),
                "atlas_bits_sha256": sha(bits[ref]),
            }
    require(set(checked) == ids, "Missing original atlas image")
    return checked


class Card(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = {}
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            attrs = dict(attrs)
            mime, encoded = attrs["src"].split(",", 1)
            require(
                attrs["alt"] not in self.images and mime.startswith("data:image/"),
                "HTML duplicate or external image",
            )
            self.images[attrs["alt"]] = base64.b64decode(encoded, validate=True)

    def handle_data(self, value):
        self.text.append(value)


def cli(bundle, arm, html=False):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    env.pop("PYTHONPATH", None)
    # Match the install's library order without importing editable-repository .pth files.
    libraries = [
        p
        for p in sys.path
        if p in {site.getusersitepackages(), *site.getsitepackages()}
    ]
    runner = (
        "import sys,runpy;sys.path.insert(0,'.');"
        f"sys.path.extend({libraries!r});"
        "runpy.run_module('scripts.read_seal_gloss',run_name='__main__')"
    )
    args = [sys.executable, "-ISB", "-c", runner, "input.jpg", "--arm", arm]
    if html:
        args.extend(["--html", "answer.html"])
    start = perf_counter()
    p = subprocess.run(
        ["/usr/bin/time", "-f", "%M", "-o", "peak.txt", *args],
        cwd=bundle,
        env=env,
        capture_output=True,
    )
    elapsed = perf_counter() - start
    require(p.returncode == 0, p.stderr.decode(errors="replace"))
    return p.stdout, {
        "wall_seconds": round(elapsed, 6),
        "max_rss_bytes": int((bundle / "peak.txt").read_text()) * 1024,
        "stdout_sha256": sha(p.stdout),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--fit-sha", required=True)
    parser.add_argument(
        "--outputs",
        required=True,
        type=Path,
        help="ZIP of exact CLI stdout and self-contained HTML cards",
    )
    args = parser.parse_args()
    require(len(os.sched_getaffinity(0)) == 1, "Run on one pinned CPU")
    release = authenticate(RELEASE / "freeze.json", args.freeze_sha)
    fit = authenticate(ROOT / MODEL / "fit.json", args.fit_sha)
    bits = atlas_bits()
    first, archives = check_archives(bits)
    references = {
        v["ref"]
        for c in first.values()
        for v in c["arms"].values()
        if v["ref"] and v["ref"].startswith("evobc:")
    }
    originals = original_atlas(references, bits)
    models = [MODEL / "fit.json", *(MODEL / n for n in fit["files"])]
    payload = {str(p): content_info(ROOT / p) for p in [*CODE, *models]}
    checks = {}
    evidence = {}
    with TemporaryDirectory(dir=CACHE) as temporary, codh.crop_archive() as load:
        bundle = Path(temporary)
        for name in payload:
            dest = bundle / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            os.link(ROOT / name, dest)
        for split, case in first.items():
            source = load(case["id"])
            (bundle / "input.jpg").write_bytes(source)
            expected = {
                "status": case["status"],
                "excluded": case["excluded"],
                "arms": {
                    name: {k: v for k, v in arm.items() if k != "ref_image"}
                    for name, arm in case["arms"].items()
                },
            }
            stdout, all_cost = cli(bundle, "all")
            all_out = json.loads(stdout)
            evidence[f"{split}/all.json"] = stdout
            require(all_out == expected, split + " JSON all")
            stdout, card_cost = cli(bundle, "open_learned", True)
            answer = json.loads(stdout)
            evidence[f"{split}/open_learned.json"] = stdout
            require(
                answer == all_out["arms"]["open_learned"], split + " native single arm"
            )
            doc = (bundle / "answer.html").read_bytes()
            evidence[f"{split}/open_learned.html"] = doc
            card = Card()
            card.feed(doc.decode())
            card.close()
            require(
                card.images["Original query"] == source, split + " original HTML JPEG"
            )
            ref = answer["ref"]
            raw = bmp_png(bits[ref]) if ref in bits else load(ref)
            with Image.open(BytesIO(card.images["Reference glyph"])) as witness:
                require(
                    witness.format == "PNG"
                    and witness.mode == "L"
                    and np.array_equal(np.asarray(witness), (1 - canonical(raw)) * 255),
                    split + " canonical HTML witness",
                )
            require(
                set(card.images) == {"Original query", "Reference glyph"},
                split + " HTML images",
            )
            require(
                all(
                    v in "".join(card.text)
                    for v in (
                        answer["text"],
                        answer["head"],
                        answer["gloss"],
                        str(answer["xu_id"]),
                        answer["ref"],
                    )
                ),
                split + " HTML reading",
            )
            checks[split] = {
                "id": case["id"],
                "source_sha256": sha(source),
                "status": case["status"],
                "matched_arms": list(all_out["arms"]),
                "all": all_cost,
                "open_learned_html": card_cost,
                "html_sha256": sha(doc),
                "html_witness_png_sha256": sha(card.images["Reference glyph"]),
                "ref_images": {
                    k: {"ref": v["ref"], "sha256": v["ref_image"]}
                    for k, v in case["arms"].items()
                },
            }
    with ZipFile(args.outputs, "x") as archive:
        for name, content in sorted(evidence.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    packages = {}
    for name in ("numpy", "Pillow", "torch", "safetensors"):
        dist = distribution(name)
        packages[name] = {
            "version": dist.version,
            "distribution_record_bytes": sum(p.size or 0 for p in dist.files or []),
        }
    info = {
        "freeze_sha256": args.freeze_sha,
        "fit_sha256": args.fit_sha,
        "outputs_zip": content_info(args.outputs),
        "authenticated_bindings": len(release["bindings"]),
        "archives": archives,
        "project_files": payload,
        "model_bytes": sum(payload[str(p)]["bytes"] for p in models),
        "code_bytes": sum(payload[str(p)]["bytes"] for p in CODE),
        "python": platform.python_version(),
        "packages": packages,
        "timing_scope": "Fresh Python process, one pinned CPU, shared installed libraries, warm filesystem caches. Wall and peak resident memory cover imports, model restore, prediction, serialization and optional HTML.",
        "cpu": next(
            v.split(":", 1)[1].strip()
            for v in Path("/proc/cpuinfo").read_text().splitlines()
            if v.startswith("model name")
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cli": checks,
        "raw_evobc": {
            "upstream_commit": HF_COMMIT,
            "publisher_zip_lfs_sha256": HF_LFS_SHA,
            "central_directory_and_footer_sha256": CENTRAL_SHA,
            "first_source_reference_images": originals,
        },
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
