"""Fit the registered historical passage writer once and seal all five optical arms."""

import argparse
from collections import Counter, defaultdict
import fcntl
import gc
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import resource
import signal
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile, ZipInfo

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from ilm.visual_lm import duan_historical_passage as motor, duan_page as page
from scripts import write_historical_passage as cli, write_duan_program as previous
from scripts.etym import duan_passage_lines as lines, duan_historical_evidence as hist
from scripts.etym import (
    prepare_duan_commentary as data,
    prepare_duan_copy_fields as fields,
)
from scripts.etym import qualify_duan_kangxi as qualification
from scripts.write_duan_glyph import png

ROOT = cli.ROOT
WORK = ROOT / "artifacts/duan_historical_passage"
RES = ROOT / "references/evidence/classical_evidence_assessment"
PROTOCOL = ROOT / "references/duan_historical_passage_writer_protocol.md"
PINS = {
    PROTOCOL: "bd18951220cbaf998a70e521d4492454ff5f4b8f5017bcbafddfabec429f9c2c",
    ROOT
    / "references/classical_evidence_assessment_protocol.md": "2a611ead30d027181cf5992d489b50d11b43692e4ac24de2b73037a6a7b34e8a",
    RES
    / "reservation.json": "fea8801aceae8d3dd9dc4e77150172031a60a38dbd32809fbd4983b93fb79661",
    previous.MODEL: "87500f7399e650ef05dbe678e1510c2d0e262c3000d2e4c17156adab91f671e9",
}
ALLOW = "也者之其此矣焉，。、；：！？"
GUARD = "曰云謂言引注註傳按案《》「」『』"
EDITION = "Kangxi zidian (1716), Open Kangxi typeset transcription"
ARMS = ("learned", "exchanged", "bm25", "quote_only", "prior")


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def admitted(coverage, review):
    hits, swapped = [coverage["counts"][k] for k in ("native", "exchanged_native")]
    return (
        coverage["heads"]["native"] >= 100
        and hits > swapped
        and hits >= 3 * swapped
        and review["qualifies"] is True
        and review["counts"]["positive"]["material"] >= 24
        and review["packet_sha256"] == coverage["training_review_packet_sha256"]
    )


def bindings(release_sha):
    final = hist.PUBLIC / "result.json"
    if data.hashfile(final) != release_sha:
        raise ValueError(
            "Source qualification differs from the externally supplied release"
        )
    cv = json.loads((hist.PUBLIC / "coverage.json").read_bytes())
    rv = json.loads((hist.PUBLIC / "material_review.json").read_bytes())
    verdict = json.loads(final.read_bytes())
    if verdict["qualifies"] is not True or any(
        data.hashfile(hist.PUBLIC / k) != h for k, h in verdict["assets"].items()
    ):
        raise ValueError("Source verdict or its signed-off evidence changed")
    if not admitted(cv, rv):
        raise ValueError(
            "Historical evidence failed its registered training qualification"
        )
    pins = PINS | fields.PINS | {ROOT / k: v for k, v in cv["bindings"].items()}
    for k, h in json.loads((RES / "reservation.json").read_bytes())["files"].items():
        pins[RES / k] = h
    for p, h in pins.items():
        if data.hashfile(p) != h:
            raise ValueError(f"Changed source: {p}")
    extra = [
        Path(mod.__file__)
        for mod in (motor, cli, lines, previous, fields, fields.parser)
    ] + [
        Path(__file__),
        ROOT / "scripts/duan_passage_cpu.py",
        ROOT / "references/classical_evidence_ballot.md",
        ROOT / "ilm/visual_lm/duan_spelling_program.py",
        ROOT / "scripts/write_duan_glyph.py",
        *[
            hist.PUBLIC / k
            for k in (
                "coverage.json",
                "material_review.json",
                "pixel_replay.json",
                "source_manifest.json",
                "train.jsonl.gz",
                "result.json",
            )
        ],
    ]
    return {
        os.path.relpath(p, ROOT) if p.is_relative_to(ROOT) else str(p): data.hashfile(p)
        for p in [*pins, *extra]
    }


def seqhash(seq):
    return sha256("\n".join(seq).encode("ascii")).hexdigest()


def train(stage, pins):
    start = monotonic()
    links, _ = qualification.training()
    families = {r["head"] for r in links}
    ev = hist.Evidence(families)
    codes, tiles, _, _ = data.make_palette(
        [dict(pairs=[("".join(sorted(families)) + ALLOW + GUARD, "")])]
    )
    chars = {c: page.tile_key(tiles[i]) for c, i in codes.items()}
    literals = {page.tile_key(tile): tile for tile in tiles}
    labels = defaultdict(set)
    observed = set()
    examples = []
    cached = {}
    missing_heads = set()
    omissions = Counter()
    by_head = {}
    for r in links:
        head = r["head"]
        if head not in cached:
            us, rs, _, om = lines.lookup(ev, head)
            cached[head] = us, rs
            by_head[head] = om
            omissions.update(
                reason for omission in om for reason in omission["reasons"]
            )
        us, rs = cached[head]
        lemma, note = r["lemma_keys"], r["note_keys"]
        observed.add(seqhash(note))
        for text, seq in ((r["text"], note), (r["lemma"], lemma)):
            for c, k in zip(text, seq, strict=True):
                labels[k].add(c)
        h = (chars[head],) if head in chars else ()
        if not h:
            missing_heads.add(head)
        tr = tuple((i, note[i : i + len(t)]) for i, t in qualification.runs(r["text"]))
        examples.append(motor.Example(r["id"], head, h, lemma, note, us, tr, rs))
    missing_pages = sum(not us for us, _ in cached.values())
    hist.Evidence.lookup.cache_clear()
    del ev, links, cached
    gc.collect()
    prep = monotonic() - start
    fitted = motor.PassageWriter(
        examples, {chars[c] for c in ALLOW}, literals, {chars[c] for c in GUARD}
    )
    with (stage / "writer.pkl").open("wb") as f:
        pickle.dump(fitted, f, protocol=5)
    with gzip.GzipFile(
        filename=str(stage / "training.json.gz"), mode="wb", mtime=0
    ) as f:
        f.write(
            data.line(
                dict(
                    note_sequence_sha256=sorted(observed),
                    characters={k: sorted(v) for k, v in labels.items()},
                    source_omissions=by_head,
                )
            )
        )
    fit = dict(
        bindings=pins,
        model_sha256=data.hashfile(stage / "writer.pkl"),
        training_sha256=data.hashfile(stage / "training.json.gz"),
        train_pages_missing=missing_pages,
        unpictured_train_heads=sorted(missing_heads),
        source_omissions=omissions,
        prep_seconds=prep,
        fit_save_seconds=monotonic() - start - prep,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **fitted.receipt,
    )
    save(stage / "fit.json", fit)
    print("Registered fit saved", fit["preference_pairs"], "preferences", flush=True)


class Pictures:
    def __init__(self, archive):
        self.archive = archive
        self.seen = set()

    def put(self, im):
        raw = png(im)
        key = sha256(raw).hexdigest()
        if key not in self.seen:
            self.archive.writestr(ZipInfo(key + ".png"), raw)
            self.seen.add(key)
        return key


def source_pages(rows, ev, palette, archive, labels):
    heads = {r["headword"] for r in rows}
    spell, spal, _ = fields.pictured_fields(heads)
    options = fields.parser.source_index(fields.DICTIONARY, heads)
    result = []
    for char, key in ev.keys.items():
        labels[key].add(char)
    for r in rows:
        h = r["headword"]
        us, _, records, om = lines.lookup(ev, h)
        pim = cli.pack(us, ev.palette)
        if cli.unpack(pim)[0] != us:
            raise ValueError("Historical page does not recover all intact units")
        for u in records:
            u["png"] = archive.put(page.pack_note(u["keys"], ev.palette))
        status, keys = spell[h]
        if keys:
            for c, k in zip(next(iter(options[h])), keys, strict=True):
                labels[k].add(c)
        head = page.pack_reply(r["head_keys"], palette)
        lemma = page.pack_reply(r["source_keys"], palette)
        for text, seq in ((h, r["head_keys"]), (r["lemma"], r["source_keys"])):
            for c, k in zip(text, seq, strict=True):
                labels[k].add(c)
        field = fields.render_field(keys, spal)
        meta = {k: r[k] for k in ("id", "entry_id", "headword", "ordinal")}
        meta.update(
            head=archive.put(head),
            source=archive.put(lemma),
            page=archive.put(pim),
            edition=EDITION,
            units=records,
            omissions=om,
            field=archive.put(field),
            field_status=status,
        )
        result.append((meta, head, lemma, pim, field))
    return result


def emit(stage, fit):
    model = cli.restore()
    prior = previous.restore()
    with gzip.open(cli.MODEL.parent / "training.json.gz", "rb") as f:
        train_data = json.load(f)
    seen = set(train_data["note_sequence_sha256"])
    labels = defaultdict(set, {k: set(v) for k, v in train_data["characters"].items()})
    rows = list(data.read_rows(RES / "sources.jsonl.gz"))
    if len(rows) != 128 or any(
        len({r[k] for r in rows}) != 128 for k in ("id", "headword")
    ):
        raise ValueError("Wrong fresh source roster")
    with gzip.open(RES / "source_tiles.bin.gz", "rb") as f:
        palette = {page.tile_key(b): b for b in iter(lambda: f.read(1024), b"")}
    ev = hist.Evidence(r["headword"] for r in rows)
    with ZipFile(stage / "pixels.zip", "w") as z:
        archive = Pictures(z)
        sources = source_pages(rows, ev, palette, archive, labels)
        used = set()
        for i, (case, head, lemma, pim, field) in enumerate(sources):
            donor, _, _, dpim, _ = sources[(i + 1) % len(sources)]
            case.update(donor_id=donor["id"], donor_page=donor["page"], arms={})
            for arm in ARMS:
                if arm == "prior":
                    out, t = previous.write(prior, lemma, field)
                    t.update(
                        status="end",
                        witness=None,
                        interval=None,
                        frame=None,
                        quote=None,
                        pieces=None,
                    )
                else:
                    ep, meta = (dpim, donor) if arm == "exchanged" else (pim, case)
                    out, t = cli.write(model, head, lemma, ep, arm)
                    t["witness"] = cli.attribute(t, meta, png(ep))
                seq = tuple(t["sequence"])
                expected = page.read_note(out)[0] if seq else ()
                if expected != seq or (
                    not seq and (out.size != (32, 32) or out.getextrema() != (255, 255))
                ):
                    raise ValueError("Output glyphs disagree with motor")
                used.update(seq)
                t.update(png=archive.put(out), verbatim_train=seqhash(seq) in seen)
                case["arms"][arm] = t
        cases = [s[0] for s in sources]
        if any(not labels[k] for k in used):
            raise ValueError("Untraceable output glyph")
        return dict(
            cases=cases,
            arms=ARMS,
            pngs=len(archive.seen),
            readbacks={k: sorted(labels[k]) for k in sorted(used)},
            pixels_sha256=None,
            model_sha256=fit["model_sha256"],
        )


def matches_fit(fit, pins):
    if fit["bindings"] == pins:
        return True
    # The first real fit completed in 62699a29. Its emission verifier
    # compared an equal list and tuple as unequal. Restore that exact
    # checkpoint only, binding the old fit and corrected emitter separately.
    original = pins | {
        "scripts/run_historical_passage_writer.py": "b7f22a63338e6e898250ad514725f369fa799da80719fd891d99295ca450a6cc"
    }
    return (
        fit["bindings"] == original
        and fit["model_sha256"]
        == "aabf4778f8e486fcbb34834ac801b1018ebe4dae1abdc8627bc99509bff7417b"
        and fit["training_sha256"]
        == "b330fbd2a210a18a9a50751b953fc14e103c316b2576965e2830c984e26ab78a"
    )


def main(release_sha):
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Assign one CPU")
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    signal.alarm(1800)
    start = monotonic()
    cpu = process_time()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = bindings(release_sha)
        directory = cli.MODEL.parent
        if not directory.exists():
            with TemporaryDirectory(dir=directory.parent) as tmp:
                stage = Path(tmp) / "fit"
                stage.mkdir()
                train(stage, pins)
                stage.rename(directory)
        fit = json.loads((directory / "fit.json").read_bytes())
        if (
            not matches_fit(fit, pins)
            or data.hashfile(cli.MODEL) != fit["model_sha256"]
            or data.hashfile(directory / "training.json.gz") != fit["training_sha256"]
        ):
            raise ValueError("Existing fit differs from registered inputs")
        dest = WORK / "emission"
        if not dest.exists():
            remaining = min(
                1800 - (monotonic() - start),
                1800 - fit["prep_seconds"] - fit["fit_save_seconds"],
            )
            if remaining < 1:
                raise RuntimeError("Production budget exhausted")
            signal.alarm(int(remaining))
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp) / "emission"
                stage.mkdir()
                t = monotonic()
                em = emit(stage, fit)
                em.update(
                    pixels_sha256=data.hashfile(stage / "pixels.zip"),
                    bindings=pins,
                    generation_seconds=monotonic() - t,
                    invocation_seconds=monotonic() - start,
                    cpu_seconds=process_time() - cpu,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    affinity=sorted(os.sched_getaffinity(0)),
                    address_space=resource.getrlimit(resource.RLIMIT_AS)[0],
                )
                save(stage / "emissions.json", em)
                save(
                    stage / "freeze.json",
                    dict(
                        fit_sha256=data.hashfile(directory / "fit.json"),
                        model_sha256=fit["model_sha256"],
                        bindings=pins,
                        files={
                            k: data.hashfile(stage / k)
                            for k in ("emissions.json", "pixels.zip")
                        },
                    ),
                )
                stage.rename(dest)
        seal = json.loads((dest / "freeze.json").read_bytes())
        if (
            seal["bindings"] != pins
            or seal["model_sha256"] != fit["model_sha256"]
            or seal["fit_sha256"] != data.hashfile(directory / "fit.json")
            or seal["files"]
            != {k: data.hashfile(dest / k) for k in ("emissions.json", "pixels.zip")}
        ):
            raise ValueError("Release authentication failed")
        print("Authenticated freeze", data.hashfile(dest / "freeze.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qualification-sha256", required=True)
    main(p.parse_args().qualification_sha256)
