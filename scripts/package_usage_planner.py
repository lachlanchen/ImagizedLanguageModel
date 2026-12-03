"""Package the evaluated PNG interface without the repository's neural imports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "references/evidence/visual_usage_planner/freeze.json"
FREEZE_SHA256 = "9831e3e3d37320286a56f8df8fdb0ba70ab710c858f32029adee60683780defd"
MODEL = "models/visual_usage_planner/planner.joblib"
MODULES = ("ilm/visual_lm/usage_planner.py", "scripts/write_usage_planner.py")

ENTRY = '''
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from scripts.write_usage_planner import main

if "-h" not in sys.argv[1:] and "--help" not in sys.argv[1:]:
    release = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    release.add_argument("--model", type=Path,
                         default=Path(sys.argv[0]).resolve().with_name("planner.joblib"))
    args, _ = release.parse_known_args()
    if sha256(args.model.read_bytes()).hexdigest() != "MODEL_SHA256":
        release.error("Expected the released word-and-frame checkpoint.")
    sys.argv.extend(["--model", str(args.model)])
main()
'''


def build(output):
    raw = FREEZE.read_bytes()
    if sha256(raw).hexdigest() != FREEZE_SHA256:
        raise ValueError("Unexpected emission release")
    pins = json.loads(raw)["bindings"]
    files = {f"{p}/__init__.py": b"" for p in ("ilm", "ilm/visual_lm", "scripts")}
    for name in MODULES:
        content = (ROOT / name).read_bytes()
        if sha256(content).hexdigest() != pins[name]:
            raise ValueError(f"Unrecognized inference source {name}")
        files[name] = content
    files["__main__.py"] = ENTRY.replace("MODEL_SHA256", pins[MODEL]).encode()
    with ZipFile(output, "w") as bundle:
        for name, content in sorted(files.items()):
            bundle.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)
