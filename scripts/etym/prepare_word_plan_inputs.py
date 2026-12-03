"""Project frozen DEV head, usage and conditioned free-output PNG references for word planning."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.etym import prepare_kaikki_chinese_senses as data

PRIMARY = data.ROOT / "references/evidence/visual_usage_writer"
OUT = data.ROOT / "references/evidence/kaikki_word_plan_inputs/sources.json"
FREEZE = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"


def project(cases):
    output = []
    for c in cases:
        examples = []
        for e in c["examples"]:
            prior = e["free"]["conditioned"]
            examples.append(
                dict(
                    id=e["id"],
                    png=e["png"],
                    prior={k: prior[k] for k in ("png", "length", "stop")},
                )
            )
        output.append(dict(id=c["id"], head=c["head"], examples=examples))
    return output


def verify(cases, archive):
    sizes = {}

    def width(png):
        if png not in sizes:
            raw = archive.read(png + ".png")
            if sha256(raw).hexdigest() != png:
                raise ValueError("PNG address mismatch")
            with Image.open(BytesIO(raw)) as image:
                image.load()
                if image.mode != "L" or image.height != 32:
                    raise ValueError("Expected a grayscale strip")
                sizes[png] = image.width
        return sizes[png]

    for c in cases:
        if len(c["examples"]) != 2 or width(c["head"]) % 32:
            raise ValueError("Invalid head or number of examples")
        for e in c["examples"]:
            p = e["prior"]
            if width(e["png"]) % 32 or p["stop"] not in ("cap", "eos"):
                raise ValueError("Invalid usage or draft stop")
            n = p["length"]
            if (
                not isinstance(n, int)
                or not 0 <= n <= 192
                or width(p["png"]) != max(1, 32 * n)
                or (p["stop"] == "cap" and n != 192)
            ):
                raise ValueError("Draft strip and length differ")
    return len(sizes)


def main():
    seal = PRIMARY / "freeze.json"
    if data.native.hashfile(seal) != FREEZE:
        raise ValueError("Primary seal changed")
    files = json.loads(seal.read_bytes())["files"]
    for p in ("emissions.json", "pixels.zip"):
        if data.native.hashfile(PRIMARY / p) != files[p]:
            raise ValueError(f"Changed {p}")
    cases = project(json.loads((PRIMARY / "emissions.json").read_bytes())["cases"])
    if (
        len(cases) != 204
        or len({c["id"] for c in cases}) != 204
        or len({e["id"] for c in cases for e in c["examples"]}) != 408
    ):
        raise ValueError("Incomplete or duplicate source IDs")
    with ZipFile(PRIMARY / "pixels.zip") as z:
        n = verify(cases, z)
    buf = data.native.line(
        dict(freeze_sha256=FREEZE, pixels_sha256=files["pixels.zip"], cases=cases)
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    if OUT.exists() and OUT.read_bytes() != buf:
        raise ValueError("Existing projection differs")
    OUT.write_bytes(buf)
    print(
        f"{len(cases)} heads, {n} unique PNGs, sources SHA256 {sha256(buf).hexdigest()}"
    )


if __name__ == "__main__":
    main()
