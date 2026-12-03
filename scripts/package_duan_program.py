"""Build the source-only inference zipapp from the frozen, evaluated writer."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "references/evidence/duan_spelling_program/freeze.json"
MODULES = (
    "ilm/visual_lm/duan_page.py",
    "ilm/visual_lm/duan_writer.py",
    "ilm/visual_lm/duan_spelling_program.py",
    "scripts/write_duan_glyph.py",
    "scripts/write_duan_program.py",
)

ENTRY = '''"""Run the released optical program on two grayscale PNGs."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from PIL import Image
from scripts.write_duan_program import restore, write

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lemma", required=True, type=Path)
parser.add_argument("--field", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--model", type=Path, default=Path(sys.argv[0]).resolve().with_name("writer.pkl"))
args = parser.parse_args()
try:
    digest = sha256()
    with args.model.open("rb") as state:
        for block in iter(lambda: state.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != "MODEL_SHA256":
        parser.error("The supplied weights differ from the published checkpoint.")
    with Image.open(args.lemma) as lemma, Image.open(args.field) as field:
        answer, trace = write(restore(args.model), lemma, field)
    answer.save(args.output, format="PNG")
except (ValueError, OSError) as e:
    parser.error(str(e))
print(trace["stop"], len(trace["sequence"]), trace["field_mode"])
'''


def build():
    release = json.loads(RELEASE.read_text())
    files = {name: b"" for name in ("ilm/__init__.py", "ilm/visual_lm/__init__.py", "scripts/__init__.py")}
    for name in MODULES:
        content = (ROOT / name).read_bytes()
        if sha256(content).hexdigest() != release["bindings"][name]:
            raise ValueError(f"Source differs from the evaluated program: {name}")
        files[name] = content
    files["__main__.py"] = ENTRY.replace("MODEL_SHA256", release["model_sha256"]).encode()
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, content in sorted(files.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    return output.getvalue()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.parse_args().output.write_bytes(build())
