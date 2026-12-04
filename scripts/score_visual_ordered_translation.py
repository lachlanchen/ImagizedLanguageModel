"""Authenticate both Chinese-only releases before measuring wording and English reconstruction."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import io
import json
from zipfile import ZipFile, ZipInfo

import numpy as np

from scripts import assess_visual_usage as a
from scripts import reserve_visual_ordered_translation as reg
from scripts.score_visual_sentence_translation import pin

RELEASE = reg.ROOT / "references/evidence/visual_ordered_translation"
PUBLIC = reg.PUBLIC
ARMS = ("ordered", "genuine_free", "hybrid", "exchanged")
COHORTS = ("external", "internal")
OLD_RELEASE = reg.ROOT / "references/evidence/visual_sentence_translation"
OLD_SEAL = "edcfc915ab72a2b8550a4bef0b8fbc8eb05c4c668e854ab0cc4d51f8a793633c"
CHAR_SHA = "e14fb93d92940a741de203cadf288a447aad0f27a0add0352ae740c7212c9995"


def archive_path(cohort):
    return RELEASE / ("pixels.zip" if cohort == "external" else "internal_pixels.zip")


def verify_cases(cases, pixels, roster):
    a.require(len(cases) == len(roster) and bool(cases), "Incomplete release")
    by_domain = defaultdict(list)
    for c, row in zip(cases, roster, strict=True):
        a.require(
            c["id"] == row["id"]
            and c["domain"] == row["domain"]
            and c["component"] == row["component"]
            and c["source"] == row["png_sha256"]
            and pixels[c["source"]],
            "Source differs",
        )
        a.require(set(c["arms"]) == set(ARMS), "Wrong arm inventory")
        for answer in c["arms"].values():
            keys = pixels[answer["png"]]
            length, stop = answer["length"], answer["stop"]
            a.require(
                isinstance(length, int)
                and not isinstance(length, bool)
                and length == len(keys)
                and 0 <= length <= 192
                and stop in ("eos", "cap")
                and (stop != "cap" or length == 192),
                "Length or stop",
            )
        by_domain[c["domain"]].append(c)
    for group in by_domain.values():
        a.require(len(group) >= 2, "Exchange requires a distinct source")
        for c, donor in zip(group, group[1:] + group[:1], strict=True):
            answer = c["arms"]["exchanged"]
            original = donor["arms"]["ordered"]
            a.require(
                answer["donor_id"] == donor["id"]
                and all(answer[k] == original[k] for k in ("png", "stop", "length")),
                "Wrong exchange",
            )


def load_release(seal, reservation_sha):
    reservation = json.loads(reg.checked(PUBLIC / "reservation.json", reservation_sha))
    pin(reg.PROTOCOL, reg.PROTOCOL_SHA)
    a.require(
        reservation["protocol_sha256"] == reg.PROTOCOL_SHA,
        "Different selection protocol",
    )
    pin(reg.SOURCES / "preparation.json", reservation["preparation_sha256"])
    pin(reg.SOURCES / "sources.zip", reservation["archive_sha256"])
    external = list(
        map(
            json.loads,
            reg.checked(
                reg.SOURCES / "sources.jsonl", reservation["roster_sha256"]
            ).splitlines(),
        )
    )
    a.require(
        reg.select(external) == reservation["panel"]
        and len(external) == reservation["population"],
        "Different selected sources",
    )
    internal = list(
        map(
            json.loads,
            reg.checked(reg.OLD / "sources.jsonl", reg.OLD_ROSTER_SHA).splitlines(),
        )
    )
    receipt = json.loads(reg.checked(RELEASE / "freeze.json", seal))
    a.require(
        receipt["bindings"].get(
            str((PUBLIC / "reservation.json").relative_to(reg.ROOT))
        )
        == reservation_sha,
        "Reservation absent from freeze",
    )
    for name, digest in receipt["bindings"].items():
        path = (reg.ROOT / name).resolve()
        a.require(
            path.is_relative_to(reg.ROOT)
            and "references.json" not in path.name
            and "targets.zip" not in path.name,
            "Unexpected target-bearing or external binding",
        )
        pin(path, digest)
    a.require(
        {
            "emissions.json",
            "internal_emissions.json",
            "pixels.zip",
            "internal_pixels.zip",
            "ordered_states.npz",
            "internal_ordered_states.npz",
        }
        <= receipt["files"].keys(),
        "Incomplete joint freeze",
    )
    for name, digest in receipt["files"].items():
        path = (RELEASE / name).resolve()
        a.require(path.is_relative_to(RELEASE), "Invalid release member")
        pin(path, digest)
    batches = {}
    for cohort, roster in zip(COHORTS, (external, internal), strict=True):
        manifest = (
            "emissions.json" if cohort == "external" else "internal_emissions.json"
        )
        cases = a.read(RELEASE / manifest)["cases"]
        pixels = a.read_pixels(archive_path(cohort))
        verify_cases(cases, pixels, roster)
        state_file = (
            "ordered_states.npz"
            if cohort == "external"
            else "internal_ordered_states.npz"
        )
        with np.load(RELEASE / state_file, allow_pickle=False) as states:
            offsets, blocks = states["offsets"], states["blocks"]
            counts = [c["arms"]["ordered"]["block_count"] for c in cases]
            a.require(
                set(states.files) == {"offsets", "blocks"}
                and offsets.dtype == np.int64
                and np.array_equal(offsets, np.cumsum([0, *counts]))
                and blocks.dtype == np.float32
                and blocks.shape == (sum(counts), 64)
                and np.isfinite(blocks).all()
                and all(1 <= k <= 49 for k in counts),
                "Invalid ordered block trace",
            )
        batches[cohort] = cases, pixels, roster
    previous = json.loads(reg.checked(OLD_RELEASE / "freeze.json", OLD_SEAL))
    before = json.loads(
        reg.checked(OLD_RELEASE / "emissions.json", previous["files"]["emissions.json"])
    )["cases"]
    for c, old in zip(batches["internal"][0], before, strict=True):
        a.require(
            c["id"] == old["id"] and c["source"] == old["source"], "Old source differs"
        )
        for arm in ("genuine_free", "hybrid"):
            a.require(
                all(
                    old["arms"][arm][k] == c["arms"][arm][k]
                    for k in ("png", "stop", "length")
                ),
                "Old control differs from original release",
            )
    return batches, reservation


def replay_codec(logits, labels):
    """Read every motor position in the supplied code stream, including the last block."""
    a.require(
        logits.ndim == 3
        and logits.shape[1:] == (4, len(labels))
        and np.isfinite(logits).all()
        and labels[0] is None,
        "Invalid native motor",
    )
    drawn = []
    for i in np.argmax(logits, axis=-1).ravel():
        if i == 0:
            return tuple(drawn), "eos"
        if len(drawn) == 192:
            return tuple(drawn), "cap"
        drawn.append(labels[i])
    return tuple(drawn), "no_eos"


def native_decode(runtime, target_png, target_keys):
    result = runtime.reconstruct(target_png)
    out = result["png"]
    keys = reg.ink_keys(out)
    labels = runtime.labels
    replay, end = replay_codec(result["logits"], labels)
    a.require(
        len(keys) == result["length"] and result["stop"] == end and keys == replay,
        "Decoded target-code logits disagree with original native PNG or stop",
    )
    known = set(labels[1:])
    unknown = [i for i, key in enumerate(target_keys) if key not in known]
    a.require(
        unknown == list(result["unknown_positions"])
        and bool(result["admissible"]) == (not unknown and len(target_keys) <= 192),
        "Codec vocabulary or length accounting differs",
    )
    return dict(
        png=sha256(out).hexdigest(),
        length=len(keys),
        stop=result["stop"],
        admissible=bool(result["admissible"]),
        unknown_positions=unknown,
        exact=bool(keys) and keys == target_keys and result["stop"] == "eos",
    ), out


def evaluate(cases, pixels, refs, target_images, runtime, fit, blobs, cache):
    ledger = []
    for c, ref in zip(cases, refs, strict=True):
        a.require(ref.id == c["id"], "Reference order differs")
        entries = []
        targets = set()
        for i, (keyseq, blob, addr) in enumerate(
            zip(ref.target_keys, target_images(ref), ref.original_ids, strict=True)
        ):
            keys = tuple(keyseq)
            targets.add(keys)
            a.require(
                keys and reg.ink_keys(blob) == keys,
                "Original English target cells differ",
            )
            h = sha256(blob).hexdigest()
            if h not in cache:
                codec, reply = native_decode(runtime, blob, keys)
                blobs[h] = blob
                blobs[codec["png"]] = reply
                cache[h] = codec
            entries.append(
                dict(
                    index=i,
                    original_id=addr,
                    target_png=h,
                    target_length=len(keys),
                    reconstruction=cache[h],
                )
            )
        arms = {}
        for arm in ARMS:
            f = c["arms"][arm]
            seq = pixels[f["png"]]
            arms[arm] = {
                **{k: f[k] for k in ("png", "length", "stop")},
                "verbatim_fit": seq in fit,
                "ink": sha256(bytes.fromhex("".join(seq))).hexdigest(),
                "exact": bool(seq) and seq in targets and f["stop"] == "eos",
            }
        ledger.append(
            dict(
                id=c["id"],
                domain=c["domain"],
                source=c["source"],
                arms=arms,
                targets=entries,
                english_any=any(t["reconstruction"]["exact"] for t in entries),
            )
        )
    return ledger


def totals(rows):
    output = {}
    for arm in ARMS:
        records = [row["arms"][arm] for row in rows]
        output[arm] = dict(
            exact=sum(v["exact"] for v in records),
            empty=sum(v["length"] == 0 for v in records),
            stops=dict(Counter(v["stop"] for v in records)),
            verbatim_fit=sum(v["verbatim_fit"] for v in records),
            distinct_native=len({v["ink"] for v in records}),
            distinct_pngs=len({v["png"] for v in records}),
            lengths=a.lengths([v["length"] for v in records]),
        )
    targets = [t for row in rows for t in row["targets"]]
    count = Counter(
        (row["english_any"], row["arms"]["ordered"]["exact"]) for row in rows
    )
    return dict(
        sources=len(rows),
        arms=output,
        attachments=len(targets),
        sources_without_targets=sum(not r["targets"] for r in rows),
        english_exact=sum(t["reconstruction"]["exact"] for t in targets),
        english_any=sum(r["english_any"] for r in rows),
        nonadmissible_attachments=sum(
            not t["reconstruction"]["admissible"] for t in targets
        ),
        with_unknown_tiles=sum(
            bool(t["reconstruction"]["unknown_positions"]) for t in targets
        ),
        beyond_cap=sum(t["target_length"] > 192 for t in targets),
        partially_representable=sum(
            0 < len(t["reconstruction"]["unknown_positions"]) < t["target_length"]
            for t in targets
        ),
        all_tiles_unknown=sum(
            len(t["reconstruction"]["unknown_positions"]) == t["target_length"]
            for t in targets
        ),
        english_stops=dict(Counter(t["reconstruction"]["stop"] for t in targets)),
        both=count[True, True],
        english_only=count[True, False],
        chinese_only=count[False, True],
        neither=count[False, False],
        first={
            f"{name}_{label}": next(
                (
                    r["id"]
                    for r in rows
                    if (
                        r["english_any"]
                        if name == "english"
                        else r["arms"]["ordered"]["exact"]
                    )
                    == value
                ),
                None,
            )
            for name in ("english", "chinese")
            for label, value in (("exact", True), ("failure", False))
        },
    )


def run(seal, reservation_sha, runtime):
    batches, _ = load_release(seal, reservation_sha)
    from scripts.etym import fresh_translation_sources as external
    from scripts.etym import visual_translation_partition as old

    rt = runtime()
    fit = {row.en for row in old.train()}
    blobs, cache = {}, {}
    results = {}
    for cohort, provider in zip(COHORTS, (external, old), strict=True):
        cases, pixels, _ = batches[cohort]
        refs = provider.references(
            freeze_path=RELEASE / "freeze.json", freeze_sha256=seal
        )
        if cohort == "external":

            def target_images(ref):
                return ref.target_pngs
        else:
            refs = list(refs)
            characters = set("".join(text for ref in refs for text in ref.translations))
            _, palette, _ = old.corpus.data.charset_bank(characters)

            def target_images(ref):
                return [old.png(keys, palette) for keys in ref.target_keys]

        rows = evaluate(cases, pixels, refs, target_images, rt, fit, blobs, cache)
        raw = b"".join(
            (json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode()
            for r in rows
        )
        path = PUBLIC / (cohort + ".jsonl.gz")
        a.save(path, gzip.compress(raw, mtime=0))
        results[cohort] = dict(
            all=totals(rows),
            ledger_sha256=a.hashfile(path),
            domains={
                d: totals([r for r in rows if r["domain"] == d])
                for d in sorted({r["domain"] for r in rows})
            },
        )
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for key, blob in sorted(blobs.items()):
            z.writestr(ZipInfo(key + ".png"), blob)
    path = (
        reg.ROOT / "artifacts/visual_ordered_translation_assessment/english_codec.zip"
    )
    a.save(path, buf.getvalue())
    a.save(
        PUBLIC / "scores.json",
        a.encode(
            dict(
                freeze_sha256=seal,
                reservation_sha256=reservation_sha,
                english_codec_sha256=a.hashfile(path),
                cohorts=results,
            )
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--reservation-sha256", required=True)
    args = p.parse_args()

    def restore():
        import torch
        from ilm.visual_lm.ordered_block_translation import BlockTranslator

        torch.set_num_threads(1)
        return BlockTranslator.load(reg.ROOT / "models/visual_block_translation")

    run(args.freeze_sha256, args.reservation_sha256, restore)


if __name__ == "__main__":
    main()
