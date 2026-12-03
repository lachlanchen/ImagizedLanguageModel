"""Verify the generative freeze before joining authentic notes, scoring or masking."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import secrets
from statistics import mean, median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from scripts import run_duan_glyph_writer as run, write_duan_glyph as cli
from scripts.etym import prepare_duan_commentary as data
from ilm.visual_lm import duan_page as page

GEN = run.WORK / "emission"
ARMS = run.ARMS
GROUPS = ("seen", "unseen", "eos")


def read_keys(raw):
    with Image.open(BytesIO(raw)) as image:
        if (
            image.format != "PNG"
            or image.mode != "L"
            or image.width % 32
            or image.height % 32
        ):
            raise ValueError("Invalid glyph PNG")
        if image.getextrema() == (255, 255):
            if image.size != (32, 32):
                raise ValueError("Noncanonical empty PNG")
            return ()
        result = []
        for y in range(0, image.height, 32):
            padding = False
            for x in range(0, image.width, 32):
                tile = image.crop((x, y, x + 32, y + 32))
                if tile.getextrema() == (255, 255):
                    padding = True
                else:
                    if padding:
                        raise ValueError("Noncontiguous glyphs")
                    result.append(
                        sha256(bytes(tile.tobytes()).translate(INVERT)).hexdigest()
                    )
        return tuple(result)


INVERT = bytes(reversed(range(256)))


def verified(expected):
    if run.digest(GEN / "freeze.json") != expected:
        raise ValueError("Unauthenticated freeze")
    seal = json.loads((GEN / "freeze.json").read_bytes())
    if (
        seal["bindings"] != run.pins()
        or run.digest(run.MODEL) != seal["model_sha256"]
        or run.digest(run.MODEL.parent / "fit.json") != seal["fit_sha256"]
    ):
        raise ValueError("Changed state or code")
    if set(seal["files"]) != {"pixels.zip", "emissions.json"} or any(
        run.digest(GEN / n) != v for n, v in seal["files"].items()
    ):
        raise ValueError("Changed emissions")
    emit = json.loads((GEN / "emissions.json").read_bytes())
    original, _ = run.held_sources()
    cases = emit["cases"]
    if [r["id"] for r in cases] != [r["id"] for r in original] or emit[
        "blind_sample"
    ] != run.sample_ids(original):
        raise ValueError("Incorrect emission roster")
    by_id = {r["id"]: r for r in original}
    with ZipFile(GEN / "pixels.zip") as z:
        pixels = {}
        for name in z.namelist():
            raw = z.read(name)
            key = sha256(raw).hexdigest()
            if name != key + ".png" or key in pixels:
                raise ValueError("Incorrect archive member")
            pixels[key] = read_keys(raw)
        touched = set()
        for row, r in zip(cases, original, strict=True):
            if any(
                row[k] != r[k]
                for k in ("index", "ordinal", "entry_id", "headword", "donor_id")
            ):
                raise ValueError("Wrong emitted source metadata")
            if (
                pixels[row["source"]] != r["keys"]
                or pixels[row["donor_source"]] != by_id[r["donor_id"]]["keys"]
            ):
                raise ValueError("Wrong lemma image or cyclic exchange")
            touched.update((row["source"], row["donor_source"]))
            if set(row["arms"]) != set(ARMS):
                raise ValueError("Missing arm")
            for v in row["arms"].values():
                seq = pixels[v["png"]]
                touched.add(v["png"])
                if (
                    seq != tuple(v["sequence"])
                    or v["stop"] != ("cap" if len(seq) == 256 else "eos")
                    or len(seq) > 256
                ):
                    raise ValueError("Output pixels or stop disagree")
        if touched != set(pixels):
            raise ValueError("Unreferenced PNGs")
    return emit, pixels


def gold():
    links = defaultdict(list)
    for e in data.load("test"):
        for n in e["notes"]:
            links[f"{e['id']}/clause/{n['target']}"].append(n)
    return links


def blind_packet(emit, pixels, links, expected):
    dest = run.PUBLIC / "blind"
    private = run.WORK / "blind"
    run.PUBLIC.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not private.exists():
        # Recounting a published experiment requires the sealed panel, never a new shuffle.
        packet = json.loads((dest / "packet.json").read_bytes())
        cards = packet["cards"]
        selected = set(emit["blind_sample"])
        expected_items = Counter(
            (r["headword"], r["source"] + ".png", v["png"] + ".png")
            for r in emit["cases"]
            if r["id"] in selected
            for v in r["arms"].values()
        )
        items = Counter((c["headword"], c["lemma_png"], c["answer_png"]) for c in cards)
        if (
            items != expected_items
            or len({c["id"] for c in cards}) != len(cards)
            or run.digest(dest / "images.zip") != packet["images_sha256"]
        ):
            raise ValueError(
                "Published anonymous packet does not match the frozen sample"
            )
        return run.digest(dest / "packet.json")
    if private.exists():
        if json.loads((private / "key.json").read_bytes())["freeze_sha256"] != expected:
            raise ValueError("Existing blind packet belongs to another freeze")
    else:
        chosen = set(emit["blind_sample"])
        rows = [r for r in emit["cases"] if r["id"] in chosen]
        lookup = {r["entry_id"]: r for r in rows}
        pal = data.load_palette()
        if run.digest(data.SOURCE) != data.SOURCE_HASH:
            raise ValueError("Changed historical source")
        originals = {}
        # The published raw JSONL contains all partitions. Only TRAIN and selected
        # held entries supply character readbacks, after predictions have frozen.
        alphabet = set()
        for r in data.read_rows(data.SOURCE):
            eid = f"duan/{r['id']}"
            if eid in lookup:
                originals[eid] = r
            if eid in lookup or data.split_of(r["char"]) == "train":
                for n in r["notes"]:
                    alphabet.update(data.normalize(n["note"]))
                    alphabet.update(data.normalize(n["text"]))
        font = ImageFont.truetype(
            str(data.FONT), 26, index=data.FACE, layout_engine=ImageFont.Layout.BASIC
        )

        @lru_cache(maxsize=None)
        def render(ch):
            im = Image.new("L", (32, 32))
            draw = ImageDraw.Draw(im)
            left, top, right, bottom = draw.textbbox(
                (16, 25), ch, font=font, anchor="ms"
            )
            x = 16 + max(0, -left) - max(0, right - 32)
            y = 25 + max(0, -top) - max(0, bottom - 32)
            draw.text((x, y), ch, font=font, anchor="ms", fill=255)
            return sha256(im.tobytes()).hexdigest()

        wanted = {
            key for row in rows for v in row["arms"].values() for key in v["sequence"]
        }
        # Cmap membership prevents tofu from entering the gloss of a supported tile.
        from fontTools.ttLib import TTFont

        with TTFont(data.FONT, fontNumber=data.FACE) as font_data:
            supported = font_data.getBestCmap()
        chars = defaultdict(list)
        for ch in sorted(alphabet):
            if ord(ch) in supported and (k := render(ch)) in wanted:
                chars[k].append(ch)

        def reading(seq):
            return "".join(
                chars[k][0]
                if len(chars[k]) == 1
                else "〔" + "／".join(chars[k]) + "〕"
                if chars[k]
                else f"〔ink {k[:10]}〕"
                for k in seq
            )

        with TemporaryDirectory(dir=run.WORK) as tmp, ZipFile(
            GEN / "pixels.zip"
        ) as original_png:
            stage = Path(tmp) / "blind"
            stage.mkdir()
            cards = []
            keymap = {}
            members = set()
            with ZipFile(stage / "images.zip", "w") as archive:

                def add(raw):
                    return run.store_png(archive, members, raw) + ".png"

                for row in rows:
                    raw = originals[row["entry_id"]]
                    lemma = data.normalize(raw["notes"][row["ordinal"]]["text"])
                    source = add(original_png.read(row["source"] + ".png"))
                    if tuple(map(render, lemma)) != pixels[row["source"]]:
                        raise ValueError("Wrong lemma reading")
                    refs = []
                    for link in links.get(row["id"], []):
                        j = int(link["id"].rsplit("/", 1)[-1])
                        text = data.normalize(raw["notes"][j]["note"])
                        image = cli.png(page.pack_note(link["query"], pal))
                        if tuple(map(render, text)) != read_keys(image):
                            raise ValueError("Wrong authentic note reading")
                        refs.append(dict(text=text, image=add(image)))
                    for arm, v in row["arms"].items():
                        ident = secrets.token_hex(12)
                        if ident in keymap:
                            raise ValueError("Opaque ID collision")
                        cards.append(
                            dict(
                                id=ident,
                                headword=raw["char"],
                                lemma=lemma,
                                lemma_png=source,
                                authentic_notes=refs,
                                answer=reading(v["sequence"]),
                                answer_png=add(original_png.read(v["png"] + ".png")),
                            )
                        )
                        keymap[ident] = dict(id=row["id"], arm=arm)
            secrets.SystemRandom().shuffle(cards)
            run.save(
                stage / "packet.json",
                dict(
                    source="Xu Shen, Shuowen Jiezi; Duan Yucai, Shuowen Jiezi Zhu (1815), shuowen.org transcription. Spaces removed for pictured layout.",
                    instructions="Assess each anonymous answer against its lemma and attached authentic notes. Repeated images remain separate cards. Bracketed glyph alternatives share exactly the same pixels. Empty answer string denotes a blank image. An empty authentic_notes list means no retained reference for this clause.",
                    rubric=dict(
                        supported_material_explanation="At least one substantive claim explaining this lemma is supported by its attached note(s). With no attached note mark false and explain uncertainty.",
                        grammatical_readable="A readable grammatical Classical Chinese utterance.",
                        complete="A complete commentary thought with a natural ending.",
                        unsupported_content="Any substantive unsupported assertion or attribution. Cite the particular wording or uncertainty in the reason.",
                    ),
                    images_sha256=run.digest(stage / "images.zip"),
                    cards=cards,
                ),
            )
            run.save(
                stage / "key.json",
                dict(
                    freeze_sha256=expected,
                    packet_sha256=run.digest(stage / "packet.json"),
                    mapping=keymap,
                ),
            )
            stage.rename(private)
    import shutil

    if not dest.exists():
        with TemporaryDirectory(dir=run.PUBLIC) as tmp:
            stage = Path(tmp) / "blind"
            stage.mkdir()
            for f in ("packet.json", "images.zip"):
                shutil.copyfile(private / f, stage / f)
            stage.rename(dest)
    for f in ("packet.json", "images.zip"):
        if run.digest(private / f) != run.digest(dest / f):
            raise ValueError("Published blind packet mismatch")
    return run.digest(dest / "packet.json")


def rates(records):
    counts = Counter()
    bits = Counter()
    for r in records:
        counts.update(r["counts"])
        bits.update(r["bits"])
    total = counts.total()
    return dict(
        events=total,
        bits=bits.total(),
        bits_per_event=bits.total() / total,
        groups={
            k: dict(
                events=counts[k],
                bits=bits[k],
                bits_per_event=bits[k] / counts[k] if counts[k] else None,
            )
            for k in GROUPS
        },
    )


def evaluate(emit, pixels, links, expected):
    w = cli.restore(run.MODEL)
    palette = data.load_palette()
    cases = []
    notes = []
    by_head = defaultdict(list)
    global_policy = w.policy()
    for r in emit["cases"]:
        targets = links.get(r["id"], [])
        row = dict(
            id=r["id"],
            entry_id=r["entry_id"],
            headword=r["headword"],
            source=r["source"],
            donor_id=r["donor_id"],
            seen_training_lemma=r["seen_training_lemma"],
            target_ids=[n["id"] for n in targets],
            arms={},
        )
        for arm, v in r["arms"].items():
            row["arms"][arm] = dict(
                png=v["png"],
                stop=v["stop"],
                length=len(v["sequence"]),
                exact=v["stop"] == "eos"
                and any(tuple(v["sequence"]) == t["query"] for t in targets),
            )
        cases.append(row)
        if targets:
            policies = dict(
                local=w.policy(pixels[r["source"]]),
                exchanged=w.policy(pixels[r["donor_source"]]),
                **{"global": global_policy},
            )
            for t in targets:
                note = dict(
                    id=t["id"],
                    clause_id=r["id"],
                    headword=r["headword"],
                    arms={a: policies[a].score(t["query"], palette) for a in ARMS},
                )
                notes.append(note)
                by_head[r["headword"]].append(note)
    if len(notes) != sum(map(len, links.values())):
        raise ValueError("Lost held links")
    macro = {
        h: {a: rates([n["arms"][a] for n in group])["bits_per_event"] for a in ARMS}
        for h, group in by_head.items()
    }
    arm_scores = {}
    ratios = {}
    for a in ARMS:
        likelihood = rates([n["arms"][a] for n in notes])
        values = [r["arms"][a] for r in cases]
        lengths = [v["length"] for v in values]
        arm_scores[a] = dict(
            likelihood=likelihood,
            headword_mean=mean(v[a] for v in macro.values()),
            exact=sum(v["exact"] for v in values),
            eos=sum(v["stop"] == "eos" for v in values),
            capped=sum(v["stop"] == "cap" for v in values),
            empty=lengths.count(0),
            distinct_pngs=len({v["png"] for v in values}),
            mean_length=mean(lengths),
            median_length=median(lengths),
            min_length=min(lengths),
            max_length=max(lengths),
        )
    for a in ("global", "exchanged"):
        ratios[a] = dict(
            bits_per_event_control_minus_local=arm_scores[a]["likelihood"][
                "bits_per_event"
            ]
            - arm_scores["local"]["likelihood"]["bits_per_event"],
            macro_control_minus_local=mean(v[a] - v["local"] for v in macro.values()),
        )
    benefit = all(delta > 0 for q in ratios.values() for delta in q.values())
    return dict(
        freeze_sha256=expected,
        scorer_sha256=run.digest(Path(__file__)),
        note_links=len(notes),
        headwords=len(by_head),
        generated_clauses=len(cases),
        attached_clauses=sum(bool(r["target_ids"]) for r in cases),
        distinct_lemma_images=emit["unique_clauses"],
        distinct_lemma_images_in_training=emit["unique_train_seen"],
        arms=arm_scores,
        paired_differences=ratios,
        conditional_likelihood_benefit=benefit,
        headword_bits_per_event=macro,
        cases=cases,
        notes=notes,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--packet-only", action="store_true")
    p.add_argument("--emission-dir", type=Path, default=GEN)
    args = p.parse_args()
    GEN = args.emission_dir
    emit, pixels = verified(args.freeze_sha256)
    links = gold()
    packet = blind_packet(emit, pixels, links, args.freeze_sha256)
    print("Masked packet SHA-256", packet, flush=True)
    if not args.packet_only:
        result = evaluate(emit, pixels, links, args.freeze_sha256)
        result["packet_sha256"] = packet
        target = run.PUBLIC / "score.json"
        with TemporaryDirectory(dir=run.PUBLIC) as tmp:
            out = Path(tmp) / "score.json"
            run.save(out, result)
            out.replace(target)
        print(json.dumps(result["arms"], indent=2), flush=True)
