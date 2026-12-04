"""Read the source-only Mandarin archive or the separately sealed, post-freeze references."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.etym import visual_translation_partition as upstream

corpus = upstream.corpus
H, require = upstream.H, upstream.require
PUBLIC = corpus.ROOT / "references/evidence/fresh_translation_sources"
PRIVATE = corpus.ROOT / "artifacts/fresh_translation_sources"
RECEIPT = PUBLIC / "preparation.json"
PROTO = corpus.ROOT / "references/fresh_translation_sources_protocol.md"
PROTO_SHA = "08cbd9c4ad1e2694c34f29c57cc648953846ec4164ede02e5cebcef29d8e6fe6"


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    domain: str
    component: str
    png: bytes
    source_text: str


@dataclass(frozen=True, slots=True)
class Ref:
    id: str
    translations: tuple[str, ...]
    original_ids: tuple[str, ...]
    credits: tuple[str, ...]
    target_keys: tuple[tuple[str, ...], ...]
    target_pngs: tuple[bytes, ...]


def receipt():
    info = json.loads(RECEIPT.read_bytes())
    require(
        info["protocol_sha256"] == PROTO_SHA
        and info["api_sha256"] == H(Path(__file__)),
        "Wrong fresh evaluation release",
    )
    return info


def checked(path, info):
    require(H(path) == info["files"][path.name], "Changed " + path.name)
    return path


def inputs():
    info = receipt()
    with checked(PUBLIC / "sources.jsonl", info).open("rb") as rows, ZipFile(
        checked(PUBLIC / "sources.zip", info)
    ) as z:
        for r in map(json.loads, rows):
            raw = z.read(r["member"])
            require(corpus.digest(raw) == r["png_sha256"], "Chinese source changed")
            yield Source(r["id"], r["domain"], r["component"], raw, r["source_text"])


def _digests(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _digests(v)
    elif isinstance(node, list):
        for v in node:
            yield from _digests(v)
    elif isinstance(node, str) and len(node) == 64:
        yield node


def references(*, freeze_path, freeze_sha256):
    """The assessor supplies the externally authenticated joint model-emission receipt."""
    freeze_path = Path(freeze_path)
    require(H(freeze_path) == freeze_sha256, "Wrong output freeze digest")
    info = receipt()
    pins = set(_digests(json.loads(freeze_path.read_bytes())))
    require(
        H(RECEIPT) in pins
        or {info["files"][k] for k in ("sources.jsonl", "sources.zip")} <= pins,
        "Output freeze does not bind the fresh source cohort",
    )
    rows = corpus.data.native.read_rows(checked(PRIVATE / "references.jsonl.gz", info))
    with ZipFile(checked(PRIVATE / "english_pngs.zip", info)) as z:
        for r in rows:
            seqs = []
            pngs = []
            for a in r["alternatives"]:
                raw = z.read(a["png_sha256"] + ".png")
                with Image.open(BytesIO(raw)) as im:
                    keys = corpus.data.read_strip(im)
                require(
                    corpus.digest(raw) == a["png_sha256"]
                    and corpus.digest(bytes.fromhex("".join(keys))) == a["en_ink"],
                    "Wrong attached English image",
                )
                seqs.append(keys)
                pngs.append(raw)
            yield Ref(
                r["id"],
                tuple(a["text"] for a in r["alternatives"]),
                tuple(
                    "tatoeba/eng/" + str(a["sentence_id"]) for a in r["alternatives"]
                ),
                tuple(a["credit"] for a in r["alternatives"]),
                tuple(seqs),
                tuple(pngs),
            )
