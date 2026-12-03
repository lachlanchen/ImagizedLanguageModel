"""Reserve a source-only panel and mask the six complete frozen answers per case."""

import argparse
from tempfile import TemporaryDirectory
import shutil
from hashlib import sha256
import json
from pathlib import Path
import secrets
from zipfile import ZipFile, ZipInfo

from scripts.etym import prepare_duan_commentary as data
from scripts.run_duan_glyph_writer import held_prefixes
from scripts.score_duan_commentary import png_bytes
from ilm.visual_lm.duan_page import pack_note

HOME_DIR = data.ROOT / "references/evidence/duan_program_assessment"
PRIVATE = data.ROOT / "artifacts/duan_program_assessment"
RESERVATION = HOME_DIR / "reservation.json"
ARMS = ("learned", "exchanged", "slot_swap", "lemma_only", "global", "prior")


def write(path, contents):
    path.write_text(
        json.dumps(contents, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def select(cases):
    seen = set()
    result = []
    for r in sorted(
        cases,
        key=lambda r: sha256(("duan-program-blind-v1|" + r["id"]).encode()).digest(),
    ):
        if r["headword"] not in seen:
            result.append(r["id"])
            seen.add(r["headword"])
            if len(result) == 24:
                break
    return result


def reserve():
    path = data._bound("dev.sources.jsonl.gz")
    cases = [
        dict(id=f"{e['id']}/clause/{i}", headword=e["char"])
        for e in held_prefixes(path)
        for i in range(len(e["clauses"]))
    ]
    assert len(cases) == 1026
    receipt = dict(
        ids=select(cases),
        clauses=len(cases),
        source_sha256=data.hashfile(path),
        registration_sha256=data.hashfile(
            data.ROOT / "references/duan_spelling_program_protocol.md"
        ),
    )
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    if RESERVATION.exists():
        assert receipt == json.loads(RESERVATION.read_bytes())
    else:
        write(RESERVATION, receipt)
    return receipt["ids"]


RUBRIC = {
    "support_beyond_spelling": "At least one substantive claim other than the spelling pair itself is supported by the supplied evidence. Identify the claim in the reason.",
    "material_support": "At least one material comment on this specific lemma is supported by the supplied evidence. Mere overlap of glyphs earns no automatic credit.",
    "whole_supported": "The whole answer is a coherent complete commentary thought supported by the authentic note(s) or the printed lemma and original field. A partial quotation may still be a complete narrower thought. Explain what is or is not covered.",
    "readable": "The answer forms a readable grammatical classical Chinese utterance.",
    "spelling_conflict": "The answer asserts a spelling inconsistent with the available original edition field. An omitted spelling or unavailable field alone is not a conflict. If an authentic note supports a different spelling, explain the variant.",
    "other_unsupported": "At least one other substantive assertion lacks support, including an unsupported numbered division, attribution or explanation. Distinguish lack of evidence from contradiction.",
}


def mask(cases, pixels, refs, source_dir, freeze):
    panel_dir = HOME_DIR / "blind"
    assigned = PRIVATE / "assignment"
    selected = reserve()
    palette = data.load_palette()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if not assigned.exists() and panel_dir.exists():
        raise ValueError("Masked packet exists; restore the original private mapping")
    if not assigned.exists():
        with TemporaryDirectory(dir=PRIVATE) as tmp:
            stage = Path(tmp) / "assignment"
            stage.mkdir()
            cards = []
            key = {}
            files = set()
            with ZipFile(stage / "images.zip", "w") as out, ZipFile(
                source_dir / "pixels.zip"
            ) as originals:

                def add(raw):
                    digest = sha256(raw).hexdigest()
                    if digest not in files:
                        out.writestr(ZipInfo(digest + ".png"), raw)
                        files.add(digest)
                    return digest + ".png"

                for row in cases:
                    if row["id"] not in selected:
                        continue
                    e = refs.raw_dev[row["entry_id"]]
                    lemma = data.normalize(e["notes"][row["ordinal"]]["text"])
                    if tuple(refs.symbols[ch] for ch in lemma) != pixels[row["source"]]:
                        raise ValueError("Incorrect specimen lemma reading")
                    source = add(originals.read(row["source"] + ".png"))
                    field = add(originals.read(row["field"] + ".png"))
                    attached = [
                        dict(text=text, png=add(png_bytes(pack_note(seq, palette))))
                        for _, seq, text in refs.linked[row["id"]]
                    ]
                    for arm, v in row["arms"].items():
                        ident = secrets.token_hex(12)
                        if ident in key:
                            raise ValueError("Duplicate opaque card ID")
                        answer = add(originals.read(v["png"] + ".png"))
                        cards.append(
                            dict(
                                id=ident,
                                headword=row["headword"],
                                lemma=lemma,
                                lemma_png=source,
                                original_spelling=refs.text(pixels[row["field"]]),
                                original_spelling_png=field,
                                authentic_notes=attached,
                                answer=refs.text(pixels[v["png"]]),
                                answer_png=answer,
                            )
                        )
                        key[ident] = dict(id=row["id"], arm=arm)
            secrets.SystemRandom().shuffle(cards)
            if len(cards) != 144:
                raise ValueError("Incomplete 24 × 6 panel")
            write(
                stage / "packet.json",
                dict(
                    source="Xu Shen, Shuowen Jiezi; Duan Yucai, Shuowen Jiezi Zhu (1815); shuowen.org transcription. The separately printed spelling comes from the original headword's Shuowen dictionary field.",
                    instructions="Judge each anonymous answer against the same original lemma, original edition spelling field and the attached authentic notes. Empty field means unavailable. Missing notes indicate no retained note for this clause. Bracketed alternatives share identical ink. Keep all cards including repeated answers. Do not infer historical falsity from a difference between readings.",
                    rubric=RUBRIC,
                    cards=cards,
                    images_sha256=data.hashfile(stage / "images.zip"),
                ),
            )
            write(
                stage / "key.json",
                dict(
                    freeze=freeze,
                    packet_sha256=data.hashfile(stage / "packet.json"),
                    mapping=key,
                ),
            )
            stage.rename(assigned)
    mapping = json.loads((assigned / "key.json").read_bytes())
    if mapping["freeze"] != freeze or mapping["packet_sha256"] != data.hashfile(
        assigned / "packet.json"
    ):
        raise ValueError("Existing assignment differs from freeze")
    if not panel_dir.exists():
        with TemporaryDirectory(dir=HOME_DIR) as tmp:
            dest = Path(tmp) / "blind"
            dest.mkdir()
            for name in ("images.zip", "packet.json"):
                shutil.copyfile(assigned / name, dest / name)
            dest.rename(panel_dir)
    for name in ("images.zip", "packet.json"):
        if data.hashfile(panel_dir / name) != data.hashfile(assigned / name):
            raise ValueError("Existing packet differs from original")
    return mapping["packet_sha256"]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    reserve()
