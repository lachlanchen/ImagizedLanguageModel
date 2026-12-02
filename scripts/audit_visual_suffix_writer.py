"""Summarize frozen scores and replay the trained model without its crop route."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from shutil import copyfile
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.natural_reason import (
    ReasonWriter,
    VisualAnswerer,
    picture,
    read_runs,
)
from scripts.natural_reason_data import MODELS as BASE, ROOT, SEED, digest
from scripts.train_visual_suffix_writer import MODELS, RESULT, WORK
from scripts.test_natural_reason_writer import png, store


def audit():
    result = RESULT / "result.json"
    if result.exists():
        raise FileExistsError(result)
    torch.set_num_threads(1)
    ledger = json.loads((RESULT / "outputs.json").read_text())
    reviews = json.loads((RESULT / "blind_readings.json").read_text())
    assert not ledger["ambiguous_readbacks"] and reviews["source_sha"] == ledger[
        "blind"
    ] == digest(WORK / "blind.json")
    assert ledger["archive"] == digest(WORK / "emissions.zip")
    raw = ROOT / "publication/ilm-nature/evidence/visual_suffix_writer_v1_outputs.zip"
    copyfile(WORK / "emissions.zip", raw)
    crop = VisualAnswerer.load(MODELS, "crop", atlas_path=BASE / "atlas.zip")
    net = ReasonWriter(len(crop.atlas))
    params = {
        k: v for k, v in crop.net.state_dict().items() if not k.startswith("trim.")
    }
    net.load_state_dict(params, strict=True)
    stripped = VisualAnswerer(net, crop.atlas)
    grades = {}
    stats = {}
    replays = []
    with ZipFile(raw) as z:
        q = Image.open(BytesIO(z.read("question.png"))).copy()
        for arm in ("whole", "crop", "common", "span", "contextual"):
            vals = []
            counts = Counter()
            for r in ledger["entries"]:
                if r["arm"] != arm:
                    continue
                page = Image.open(BytesIO(z.read(f"{r['case']:02d}/page.png"))).copy()
                body = [w for row in read_runs(page)[1:] for w in row]
                data = z.read(r["member"])
                assert sha256(data).hexdigest() == r["png"]
                words = [w for row in read_runs(Image.open(BytesIO(data))) for w in row]
                assert len(words) == r["word_images"]
                contiguous = bool(words) and any(
                    body[j : j + len(words)] == words for j in range(len(body))
                )
                g = reviews["ratings"][r["head"]]["grades"][r["review_id"]]
                vals.append(g)
                counts.update(
                    dict(
                        stopped=int(r["stopped"]),
                        exact_fragment=int(r["exact_span"]),
                        contiguous=int(contiguous),
                        complete_contiguous=int(g == 2 and contiguous),
                        extra_support=int(bool(r["new_support_positions"])),
                    )
                )
                if arm == "crop":
                    out, stop = stripped.answer(page, q)
                    blob = png(picture(out))
                    replays.append(
                        dict(
                            case=r["case"],
                            head=r["head"],
                            original=r["png"],
                            replay=sha256(blob).hexdigest(),
                            same_png=blob == data,
                            same_stop=stop == r["stopped"],
                        )
                    )
                    if blob != data:
                        (WORK / (f"disabled-{r['case']:02d}.png")).write_bytes(blob)
            assert len(vals) == 24
            grades[arm] = np.array(vals)
            stats[arm] = dict(
                complete=vals.count(2),
                partial=vals.count(1),
                unusable=vals.count(0),
                **counts,
            )
    diff = (grades["crop"] == 2).astype(int) - (grades["whole"] == 2)
    rng = np.random.default_rng(SEED)
    ci = np.quantile(
        diff[rng.integers(0, 24, size=(20000, 24))].mean(1), [0.025, 0.975]
    ).tolist()
    store(
        result,
        dict(
            arms=stats,
            paired_95=ci,
            complete_wins=int((diff > 0).sum()),
            complete_losses=int((diff < 0).sum()),
            passed=bool(
                stats["crop"]["complete"] >= 12 and diff.sum() >= 4 and ci[0] > 0
            ),
            archive=ledger["archive"],
            grades=digest(RESULT / "blind_readings.json"),
            ablation=replays,
            equal_crop_disabled=sum(r["same_stop"] and r["same_png"] for r in replays),
        ),
    )
    print(
        stats,
        ci,
        "identical without route",
        sum(r["same_png"] and r["same_stop"] for r in replays),
    )


if __name__ == "__main__":
    audit()
