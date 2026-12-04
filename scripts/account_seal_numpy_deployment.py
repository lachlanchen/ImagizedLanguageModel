"""Complete the package-to-import and product-only byte accounting after the serving run."""

from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/seal_numpy_serving"
TIMING_SHA = "2f085ccdf686a298860eee6777189f85bf1e13af4c308422d9ec916b66b466b6"
PROBE = "scripts/verify_seal_numpy_serving.py"
# Public wheel distribution names that differ from import names.
ALIASES = {"PIL": "pillow", "torchgen": "torch"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(record):
    files = dict(record["project_files"])
    del files[PROBE]  # imported by the measurement driver, outside the public CLI
    for name, entry in files.items():
        path = ROOT / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Project dependency changed: {name}")
    distributions = {}
    all_files = set()
    for root in record["imported_roots"]:
        dist = metadata.distribution(ALIASES.get(root, root))
        name = dist.metadata["Name"]
        paths = {
            p.resolve()
            for item in dist.files or ()
            if (p := Path(dist.locate_file(item))).is_file()
        }
        spec = util.find_spec(root)
        if (
            spec is None
            or spec.origin is None
            or Path(spec.origin).resolve() not in paths
        ):
            raise ValueError(
                f"Recorded files do not contain the installed {root} import"
            )
        if name not in distributions:
            distributions[name] = dict(
                version=dist.version,
                files=len(paths),
                bytes=sum(p.stat().st_size for p in paths),
            )
            all_files.update(paths)
    return dict(
        project_files=files,
        project_bytes=sum(f["bytes"] for f in files.values()),
        shared_model_bytes=record["asset_bytes"],
        distributions=distributions,
        distinct_distribution_file_bytes=sum(p.stat().st_size for p in all_files),
        mapped_site_file_bytes=record["mapped_site_file_bytes"],
        torch_loaded=record["torch_loaded"],
    )


def main():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    if (
        len(os.sched_getaffinity(0)) != 1
        or int((cg / "memory.max").read_text()) > 2 * 1024**3
        or (cg / "memory.swap.max").read_text().strip() != "0"
    ):
        raise ValueError("Expected one CPU, at most 2 GiB, zero swap")
    result = OUT / "result.json"
    if digest(result) != TIMING_SHA:
        raise ValueError("Unknown measured run")
    previous = json.loads(result.read_bytes())
    for name, pin in previous["files"].items():
        if digest(OUT / name) != pin:
            raise ValueError(f"Changed measured evidence: {name}")
    for name, pin in previous["bindings"].items():
        if digest(ROOT / name) != pin:
            raise ValueError(f"Changed binding: {name}")
    original = json.loads((OUT / "deployment.json").read_bytes())
    receipt = dict(
        serving_result_sha256=TIMING_SHA,
        accounting_script_sha256=digest(Path(__file__)),
        deployment={backend: inventory(record) for backend, record in original.items()},
    )
    target = OUT / "receipt.json"
    with target.open("x") as f:
        f.write(
            json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
    print(digest(target))


if __name__ == "__main__":
    main()
