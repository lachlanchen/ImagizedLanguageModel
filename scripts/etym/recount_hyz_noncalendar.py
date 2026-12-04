"""Recount temporal availability without publishing any individual temporal code."""

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from scripts.etym import qualify_hyz_noncalendar as q
from scripts.etym import schwartz_propositions as dev


def parts(code):
    """Separate role-specific named days from relative day expressions and intervals."""
    if not code:
        return None
    code = code.removeprefix("by_")
    if code in q.src.STEMS:
        return (code,)
    for s in q.src.STEMS:
        for b in q.src.BRANCHES:
            if code == s + b:
                return s, b
    return None


def count():
    reserve = q.OUT / "reservation.json"
    q.require(
        q.H(reserve.read_bytes())
        == "0d7a0202168122ef139b9126abe01a4c9282a1f8d9a979e64608dace828c1e9c",
        "Unsealed selection",
    )
    registration = json.loads(reserve.read_bytes())
    for name, h in registration["files"].items():
        q.require(q.H((q.OUT / name).read_bytes()) == h, "Source artifact changed")
    sr = q.OUT / "source_review.json"
    q.require(
        q.H(sr.read_bytes())
        == "8d0c93d2aa037b08a430ff55ce6111c2a7c7fec9205ee5d1a1abc913be9aa2ef",
        "Changed blind review",
    )
    source = q.src.rows(q.OUT / "sources.jsonl.gz")
    manual = json.loads(sr.read_bytes())
    path = q.WORK / "temporal.references.json"
    annotations = json.loads(path.read_bytes())
    q.require(
        len(annotations["commitment_nonce"]) == 64
        and annotations["reservation_sha256"] == q.H(reserve.read_bytes()),
        "Unbound private references",
    )
    old, forbidden = q.bound_old()
    previous = list(dev.features())
    q.require(
        len(previous) == 95 and {r["piece"] for r in previous} == old,
        "Unexpected comparison population",
    )
    new_images = set()
    optical = {r["id"]: r for r in q.reader.roster("huadong")}
    with ZipFile(q.OUT / "pixels.zip") as z:
        for r, v, checked in zip(
            source, annotations["records"], manual["cases"], strict=True
        ):
            q.require(
                checked["account"] == r["account"]
                and checked["match"]
                and r["piece"] not in old,
                "Nonindependent account",
            )
            q.require(
                all(v[k] == r[k] for k in ("piece", "reader_id", "account"))
                and v["printed_boundary"] == "complete",
                "Misaddressed reference",
            )
            q.require(
                v["english_sha256"] == q.H(q.previous.read_answer(r).encode()),
                "Private reference mismatch",
            )
            for kind, im in r["source"].items():
                actual = z.read(im["png_sha256"] + ".png")
                q.require(q.H(actual) == im["png_sha256"], "Different raw strip")
                strip = Image.open(BytesIO(actual)).convert("L")
                for crop in im["crops"]:
                    x = crop["strip_x"]
                    _, _, w, h = crop["xywh"]
                    q.require(
                        q.H(strip.crop((x, 0, x + w, h)).tobytes())
                        == crop["gray_sha256"],
                        "Wrong raw sign region",
                    )
                h = q.H(q.reader.strip(optical[r["reader_id"]], kind))
                q.require(
                    h == r["canonical"][kind]
                    and h not in forbidden
                    and h not in new_images,
                    "Duplicated or changed native input",
                )
                new_images.add(h)
    records = annotations["records"]
    stats = {}
    for role in ("divination_day", "event_day"):
        old_codes = [r["features"][role] for r in previous if role in r["features"]]
        old_parts = {v for code in old_codes if (v := parts(code))}
        seen_stems = {t[0] for t in old_parts}
        seen_branches = {t[1] for t in old_parts if len(t) == 2}
        classes = defaultdict(list)
        novel = []
        covered = []
        for r in records:
            temporal = r[role]
            status, code = temporal["status"], temporal["code"]
            q.require(
                status in ("absent", "ambiguous", "named", "relative")
                and (code is None) == (status in ("absent", "ambiguous")),
                "Invalid private role",
            )
            classes[status].append(r["piece"])
            if status == "named":
                p = parts(code)
                q.require(p is not None, "Unknown named code")
                if len(p) == 2 and p not in old_parts:
                    novel.append(r["piece"])
                    if p[0] in seen_stems and p[1] in seen_branches:
                        covered.append(r["piece"])
        stats[role] = dict(
            previous_supported_accounts=len(old_codes),
            previous_distinct_answer_codes=len(set(old_codes)),
            previous_distinct_named_days=len(old_parts),
            states={
                k: {"lines": len(v), "pieces": len(set(v))} for k, v in classes.items()
            },
            new_pair_absent_from_previous=dict(
                lines=len(novel), pieces=len(set(novel))
            ),
            new_pair_absent_but_components_attested=dict(
                lines=len(covered), pieces=len(set(covered))
            ),
            named_eight_piece_gate=len(set(classes["named"])) >= 8,
            compositional_eight_piece_gate=len(set(covered)) >= 8,
        )
    joint = Counter(
        (r["divination_day"]["status"] == "named", r["event_day"]["status"] == "named")
        for r in records
    )
    result = dict(
        source_reservation_sha256=q.H(reserve.read_bytes()),
        source_review_sha256=q.H(sr.read_bytes()),
        private_reference_sha256=q.H(path.read_bytes()),
        development_features_sha256=q.H(
            (dev.PUBLIC / "features.jsonl.gz").read_bytes()
        ),
        processing_sha256=q.H(Path(__file__).read_bytes()),
        secure_accounts=len(records),
        new_pieces=len({r["piece"] for r in records}),
        original_sign_positions=sum(
            r["positions"]
            if "positions" in r
            else len(r["source"]["facsimile"]["crops"])
            for r in source
        ),
        spot_checks_outside_eligible=len(manual["excluded_controls"]),
        named_in_both_roles=joint[True, True],
        neither_role_named=joint[False, False],
        role_support=stats,
    )
    (q.OUT / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    count()
