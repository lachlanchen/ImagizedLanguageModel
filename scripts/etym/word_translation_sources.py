"""New Tatoeba Chinese inputs, sealed English references, and historical DEV sense options."""

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.etym import fresh_translation_sources as old

Source, Ref = old.Source, old.Ref
corpus, H, require = old.corpus, old.H, old.require
ROOT = corpus.ROOT
PUBLIC = ROOT / "references/evidence/word_translation_sources"
PRIVATE = ROOT / "artifacts/word_translation_sources"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/word_translation_sources_protocol.md"
PROTO_SHA = "130d95c91ca449c5ee908fce6de72bf8be25dbf8dc8cef1c8c68225280691d25"
USAGE = ROOT / "references/evidence/visual_usage_writer"
USAGE_SHA = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"


def receipt():
    info = json.loads(RECEIPT.read_bytes())
    require(
        info["protocol_sha256"] == PROTO_SHA == H(PROTOCOL)
        and info["api_sha256"] == H(Path(__file__)),
        "Wrong word translation release",
    )
    return info


def inputs():
    info = receipt()
    with old.checked(PUBLIC / "sources.jsonl", info).open("rb") as f, ZipFile(
        old.checked(PUBLIC / "sources.zip", info)
    ) as z:
        for r in map(json.loads, f):
            raw = z.read(r["member"])
            require(corpus.digest(raw) == r["png_sha256"], "Changed Chinese PNG")
            yield Source(r["id"], r["domain"], r["component"], raw, r["source_text"])


def references(*, freeze_path, freeze_sha256):
    path = Path(freeze_path)
    require(H(path) == freeze_sha256, "Wrong joint freeze digest")
    info = receipt()
    pins = set(old._digests(json.loads(path.read_bytes())))
    require(
        H(RECEIPT) in pins
        or {info["files"][k] for k in ("sources.zip", "sources.jsonl")} <= pins,
        "Joint freeze does not bind the new cohort",
    )
    with ZipFile(old.checked(PRIVATE / "english_pngs.zip", info)) as z:
        for r in corpus.data.native.read_rows(
            old.checked(PRIVATE / "references.jsonl.gz", info)
        ):
            alts = r["alternatives"]
            seqs, pngs = [], []
            for a in alts:
                raw = z.read(a["png_sha256"] + ".png")
                with Image.open(BytesIO(raw)) as im:
                    seq = corpus.data.read_strip(im)
                require(
                    corpus.digest(raw) == a["png_sha256"]
                    and corpus.digest(bytes.fromhex("".join(seq))) == a["en_ink"],
                    "English image differs",
                )
                seqs.append(seq)
                pngs.append(raw)
            yield Ref(
                r["id"],
                tuple(a["text"] for a in alts),
                tuple(f"tatoeba/eng/{a['sentence_id']}" for a in alts),
                tuple(a["credit"] for a in alts),
                tuple(seqs),
                tuple(pngs),
            )


def _dictionary():
    info = receipt()
    return json.loads(old.checked(PUBLIC / "kaikki_dev.json", info).read_bytes())


def kaikki_sources():
    """Yield the original 204 source boards in release order. PNG addresses have no extension."""
    yield from _dictionary()["cases"]


def kaikki_readings():
    """Yield source-side records {id,head,page,examples:[{id,text}],candidates:[{id,text}]}."""
    yield from _dictionary()["readings"]


@lru_cache(maxsize=1)
def _kaikki_pixels():
    info = _dictionary()
    path = USAGE / "pixels.zip"
    require(H(path) == info["archive_sha256"], "Wrong original usage image archive")
    addresses = set()
    for r in info["cases"]:
        addresses.add(r["head"])
        addresses.update(v["png"] for v in r["examples"] + r["candidates"])
    with ZipFile(path) as z:
        pixels = {h: z.read(h + ".png") for h in addresses}
    require(
        all(corpus.digest(raw) == h for h, raw in pixels.items()),
        "Changed source or candidate PNG",
    )
    return pixels


def kaikki_png(sha):
    """Return only an addressed DEV head, usage or English option PNG."""
    return _kaikki_pixels()[sha]
