"""Publish only membership and original rubbing addresses for non-null topic tasks."""

from io import BytesIO
from pathlib import Path
import json
from PIL import Image
from scripts.etym import oracle_account_data as reader_data
from scripts.etym import schwartz_propositions as study
from scripts.etym import hyz_accounts


def exact_strip(row):
    source = row["source"]["rubbing"]
    path = study.original.PRIVATE / ("rubbing-" + Path(source["member"]).name)
    raw = path.read_bytes()
    study.need(study.sha(raw) == source["member_sha256"], str(path))
    with Image.open(BytesIO(raw)) as photo:
        gray = photo.convert("L")
    chips = []
    for loc in source["crops"]:
        x, y, w, h = loc["xywh"]
        chip = gray.crop((x, y, x + w, y + h))
        study.need(study.sha(chip.tobytes()) == loc["gray_sha256"], str(loc["xywh"]))
        chips.append(chip)
    strip = Image.new(
        "L", (sum(im.width for im in chips), max(im.height for im in chips)), 255
    )
    x = 0
    for chip in chips:
        strip.paste(chip, (x, 0))
        x += chip.width
    buf = BytesIO()
    strip.save(buf, format="PNG")
    return buf.getvalue()


def project():
    annotated = list(study.features())
    roster = {r["id"]: r for r in reader_data.roster("huadong")}
    source = {
        r["account"]: r for tier in ("exact", "expanded") for r in study.cases(tier)
    }
    out = []
    for a in sorted(annotated, key=lambda a: (a["piece_index"], a["group_index"])):
        if "topic" not in a["features"]:
            continue
        rid = f"{a['piece']}/{a['group_index']}"
        row = source[a["account"]]
        raw = (
            hyz_accounts.image(row, "rubbing")
            if a["tier"] == "expanded"
            else exact_strip(row)
        )
        r = roster[rid]
        reader_png = reader_data.strip(r, "rubbing")
        out.append(
            dict(
                id="HYZ/" + a["account"],
                account=a["account"],
                reader_id=rid,
                piece=a["piece"],
                tier=a["tier"],
                rubbing_strip_sha256=study.sha(raw),
                reader_64_rubbing_sha256=study.sha(reader_png),
            )
        )
    return out


if __name__ == "__main__":
    result = project()
    path = study.PUBLIC / "topic.sources.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(len(result), study.sha(path.read_bytes()))
