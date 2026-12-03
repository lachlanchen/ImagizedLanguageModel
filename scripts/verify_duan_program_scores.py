"""Independently count stopped pixel matches, training-note reuse and exact note forms."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
from scripts.etym import prepare_duan_commentary as data
from scripts.etym.duan_pronunciation_sources import SHORT_NOTE

ROOT = data.ROOT
DEST = ROOT / "references/evidence/duan_spelling_program"
FROZEN = "ea2c1dd58124e4b07cb347671b1fb7be9c7d6623b6196c873c8d30d79439a65e"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def cropped(blob):
    invert = bytes(reversed(range(256)))
    with Image.open(BytesIO(blob)) as im:
        tiles = []
        for y in range(0, im.height, 32):
            for x in range(0, im.width, 32):
                gray = im.crop((x, y, x + 32, y + 32))
                if gray.getextrema() != (255, 255):
                    tiles.append(sha256(gray.tobytes().translate(invert)).hexdigest())
    return tuple(tiles)


def verify():
    from scripts.duan_program_panel import ARMS

    archive = ROOT / "artifacts/duan_spelling_program/emission"
    require(data.hashfile(archive / "freeze.json") == FROZEN, "Incorrect release")
    freeze = json.loads((archive / "freeze.json").read_bytes())
    for n, d in freeze["files"].items():
        require(data.hashfile(archive / n) == d, "Incorrect frozen file")
    score = json.loads((DEST / "score.json").read_bytes())
    for n, d in score["files"].items():
        require(data.hashfile(DEST / n) == d, "Changed scored product")
    cases = json.loads((archive / "emissions.json").read_bytes())["cases"]
    answers = {v["png"] for r in cases for v in r["arms"].values()}
    with ZipFile(archive / "pixels.zip") as z:
        decoded = {d: cropped(z.read(d + ".png")) for d in answers}
    train = {tuple(n["query"]) for e in data.load("train") for n in e["notes"]}
    dev = defaultdict(list)
    for e in data.load("dev"):
        for n in e["notes"]:
            dev[f"{e['id']}/clause/{n['target']}"].append((n["id"], tuple(n["query"])))
    exact = Counter()
    novel = Counter()
    note_ids = set()
    for c, g in zip(
        cases, data.read_rows(DEST / "clause_scores.jsonl.gz"), strict=True
    ):
        require(c["id"] == g["id"], "Different clause order")
        for a in ARMS:
            v = c["arms"][a]
            seq = decoded[v["png"]]
            ids = [
                i
                for i, q in dev[c["id"]]
                if q == seq and v["stop"] in ("program_end", "eos")
            ]
            require(
                g["arms"][a]["exact"] == bool(ids)
                and g["arms"][a]["novel"] == (seq not in train),
                "Different whole answer grade",
            )
            exact[a] += bool(ids)
            novel[a] += seq not in train
            if a == "learned":
                note_ids.update(ids)
    require(
        all(
            exact[a] == score["arms"][a]["exact"]["all"]
            and novel[a] == score["arms"][a]["novel"]
            for a in ARMS
        ),
        "Different aggregate",
    )
    roster = {
        r["raw_row"]: r for r in data.read_rows(data._bound("dev.sources.jsonl.gz"))
    }
    forms = Counter()
    exact_forms = Counter()
    exceptions = []
    require(data.hashfile(data.SOURCE) == data.SOURCE_HASH, "Raw edition changed")
    with gzip.open(data.SOURCE, "rb") as f:
        for i, line in enumerate(f):
            if i not in roster:
                continue
            raw = json.loads(line)
            for n in roster[i]["notes"]:
                ident = n["id"]
                text = data.normalize(
                    raw["notes"][int(ident.rsplit("/", 1)[1])]["note"]
                )
                if SHORT_NOTE.fullmatch(text):
                    form = "spelling_division"
                elif "古音在" in text and SHORT_NOTE.fullmatch(
                    text.replace("切。古音在", "切。", 1)
                ):
                    form = "spelling_old_sound_division"
                else:
                    form = "other"
                forms[form] += 1
                if ident in note_ids:
                    exact_forms[form] += 1
                    if form != "spelling_division":
                        exceptions.append(dict(id=ident, text=text))
    require(sum(exact_forms.values()) == len(note_ids), "Missing exact form in edition")
    return dict(
        freeze=FROZEN,
        score_sha256=data.hashfile(DEST / "score.json"),
        checked_answers=len(cases) * len(ARMS),
        distinct_answer_pngs=len(decoded),
        exact=dict(exact),
        novel=dict(novel),
        authentic_note_forms=dict(forms),
        learned_exact_forms=dict(exact_forms),
        other_than_short_exact=exceptions,
        training_and_dev_exact_note_overlap=len(
            train & {q for notes in dev.values() for _, q in notes}
        ),
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True, ensure_ascii=False))
