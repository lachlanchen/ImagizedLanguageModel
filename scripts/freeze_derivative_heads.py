"""Run the four registered lexical readers on isolated head images and seal the outputs."""

import argparse
import fcntl
import gzip
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageChops

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data


DESTINATION = data.PUBLIC.with_name("derivative_head_only")
OLD = data.ROOT / "artifacts/optical_word_derivation"
MODEL = data.ROOT / "models/pictured_head_analysis"
PROTOCOLS = {
    "references/derivative_head_only_protocol.md":
        "451c4ebafefeff3446ddd64d62dda9c592a06b6eae2bff953b5e458a56ad4674",
    "references/pictured_head_analysis_protocol.md":
        "e7515dbf7cf0495854833556925e029a8282ade35e2978604f80a06e838f728c",
}
ARMS = ("program", "nearest", "joint", "literal")


def document(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def pins(old_code_sha, joint_fit_sha):
    bindings = {}

    def bind(path, expected):
        actual = data.sha(path)
        data.check(actual == expected, "Changed file: " + str(path))
        bindings[str(path.relative_to(data.ROOT))] = actual

    for path, pin in PROTOCOLS.items():
        bind(data.ROOT / path, pin)
    bind(data.RECEIPT, data.PREPARATION_SHA256)
    for split in data.SPLITS:
        name = split + ".sources.jsonl.gz"
        bind(data.PUBLIC / name, data.manifest()["files"][name])
    old_fit = OLD / "fit.json"
    bind(old_fit, "828677d12768a76f7adda02bf6cff926c119aeb369d69c5c45a61456847f4762")
    older = json.loads(old_fit.read_bytes())
    bind(OLD / "weights.json.gz", older["weights"])
    bind(data.ROOT / "ilm/visual_lm/word_derivation.py", older["bindings"]["model"])
    bind(data.ROOT / "ilm/derivative_head_reader.py", old_code_sha)
    bind(data.ROOT / "models/derivative_head_reader/ascii32.ink.gz",
         "6945acba1b6b998dbc8a077df5068d88215b38e42276cbcd8f61831febcdf3b1")
    optics = data.ROOT / "ilm/derivative_source_adapter.py"
    bind(optics, data.sha(optics))
    bind(MODEL / "fit.json", joint_fit_sha)
    fitted = json.loads((MODEL / "fit.json").read_bytes())
    for name, pin in fitted["files"].items():
        data.check(Path(name).name == name, "Expected a model asset basename")
        bind(MODEL / name, pin)
    for name, pin in fitted["bindings"].items():
        path = (data.ROOT / name).resolve()
        data.check(path.is_relative_to(data.ROOT), "Expected a repository binding")
        bind(path, pin)
    for path in (Path(__file__).resolve(), Path(ink.__file__).resolve(), Path(data.__file__).resolve()):
        bind(path, data.sha(path))
    return bindings


def verify_crop(source, isolated):
    """Check physical cell content, exact width and single-row geometry independently."""
    with Image.open(BytesIO(source)) as page, Image.open(BytesIO(isolated)) as head:
        data.check(head.format == "PNG" and not head.info, "Metadata in head crop")
        page = page.convert("L")
        data.check(page.height == 4 * ink.HEIGHT, "Unexpected compound page")
        top = page.crop((0, 0, page.width, ink.HEIGHT))
        bbox = ImageChops.invert(top).getbbox()
        data.check(bbox is not None, "Empty source head")
        width = ((bbox[2] + ink.WIDTH - 1) // ink.WIDTH) * ink.WIDTH
        data.check(head.size == (width, ink.HEIGHT), "Side information in head dimensions")
        original = top.crop((0, 0, width, ink.HEIGHT))
        data.check(head.convert("L").tobytes() == original.tobytes(), "Head ink changed")
        return width // ink.WIDTH


def predict(models, head_png, cells):
    outputs = {}
    for arm in ARMS:
        if arm in ("program", "nearest") and cells > 32:
            outputs[arm] = dict(
                head=ink.read(head_png, 1)[0], base=None, affix=None, status="abstain",
                reason="over_32_cells", raw=dict(base=None, prefix=None, suffix=None),
            )
        else:
            outputs[arm] = models[arm].predict(head_png, arm=arm)
    return outputs


def freeze(old_sha, fit_sha):
    from ilm.derivative_head_reader import Reader, crop_head
    from ilm.pictured_head_analysis import JointReader

    bindings = pins(old_sha, fit_sha)
    cpu_start, start = process_time(), perf_counter()
    old = Reader.load()
    old_restore = perf_counter() - start
    begin = perf_counter()
    joint = JointReader.load(MODEL)
    joint_restore = perf_counter() - begin
    models = dict(program=old, nearest=old, joint=joint, literal=joint)
    cached = {}
    expected_counts = dict(dev=699, test=811)
    counts = {}
    with TemporaryDirectory(dir=DESTINATION.parent) as temp:
        stage = Path(temp)
        with ZipFile(stage / "heads.zip", "w", ZIP_STORED) as pictures:
            for split in data.SPLITS:
                rows = []
                ids, head_keys = set(), set()
                for item in data.inputs(split):
                    raw = ink.source(*(item[k] for k in ink.FIELDS))
                    data.check(data.digest(raw) == item["source"], "Cannot reproduce source")
                    head = crop_head(raw)
                    key = data.digest(head)
                    cells = verify_crop(raw, head)
                    if key not in cached:
                        cached[key] = predict(models, head, cells)
                        pictures.writestr(key + ".png", head)
                    data.check(item["id"] not in ids, "Repeated source ID")
                    ids.add(item["id"])
                    head_keys.add(key)
                    rows.append(dict(
                        id=item["id"], group=item["group"], source=item["source"],
                        head_png=key, split=split, arms=cached[key],
                    ))
                data.check(len(rows) == expected_counts[split], "Incomplete source roster")
                stream = b"".join(map(document, rows))
                (stage / (split + ".emissions.jsonl.gz")).write_bytes(gzip.compress(stream, mtime=0))
                counts[split] = dict(rows=len(rows), distinct_heads=len(head_keys))
        with ZipFile(stage / "heads.zip") as pictures:
            data.check(set(pictures.namelist()) == {key + ".png" for key in cached}, "Wrong head inventory")
            for key in cached:
                data.check(data.digest(pictures.read(key + ".png")) == key, "Damaged head image")
        result = dict(
            bindings=bindings, files={p.name: data.sha(p) for p in sorted(stage.iterdir())},
            counts=counts, distinct_heads=len(cached), arms=ARMS,
            restore_seconds=dict(older=old_restore, joint=joint_restore),
            elapsed_seconds=perf_counter() - start, cpu_seconds=process_time() - cpu_start,
            peak_process_bytes=1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            input="One metadata-free, tightly cropped native head strip per distinct PNG. No dictionary gloss lookup.",
        )
        (stage / "freeze.json").write_bytes(document(result))
        stage.rename(DESTINATION)
    return data.sha(DESTINATION / "freeze.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-code-sha", required=True)
    parser.add_argument("--joint-fit-sha", required=True)
    args = parser.parse_args()
    private = data.ROOT / "artifacts/derivative_head_only"
    private.mkdir(parents=True, exist_ok=True)
    with (private / "owner.lock").open("a") as owned:
        fcntl.flock(owned, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DESTINATION.exists():
            sys.exit("Frozen derivative head release already exists")
        print(freeze(args.old_code_sha, args.joint_fit_sha), flush=True)
