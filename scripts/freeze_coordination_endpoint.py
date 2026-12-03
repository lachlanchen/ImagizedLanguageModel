"""Freeze the three restored free writers on original and changed source images."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from PIL import Image
import torch
from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
from ilm.visual_lm.coordination_endpoint import CoordinationEndpointWriter
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from scripts.etym.audit_discourse_coverage import line, packed, read, require, save, sha
from scripts.etym.prepare_clause_splice import render
from scripts.evaluate_visual_clause_split import groups_from_png
from scripts.fit_coordination_endpoint import OUT, MODEL, REG, ROOT, resources
from scripts.fit_visual_spans import Images
from scripts.replay_opening_choice_cli import FIT_SHA, PUBLIC as RELEASE
from scripts.train_visual_clause_splice import BAND, band_case
from scripts.write_coordination_endpoint import replies, BOUNDARY
from scripts.write_visual_clause_splice import source_words

CREDIT = "DiscoFuse Wikipedia, Mor Geva, Eric Malmi, Idan Szpektor and Jonathan Berant (2019), from Wikipedia contributors. CC BY-SA 3.0. Modified into native PNGs, nonce interventions and machine-generated revisions."


def freeze():
    from scripts.etym import prepare_coordination_endpoint as data

    start = monotonic()
    resources()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not (OUT / "freeze.json").exists(), "Existing output freeze")
    fit = read(OUT / "fit.json")
    require(
        sha(MODEL) == fit["model_sha256"] and sha(REG) == fit["registration_sha256"],
        "Changed fit or protocol",
    )
    for name, h in fit["code"].items():
        require(sha(ROOT / name) == h, "Changed estimator source")
    require(sha(RELEASE / "fit.json") == FIT_SHA, "Changed released boundary binding")
    bindings = {
        k: h
        for k, h in read(RELEASE / "fit.json")["bindings"]["sha256"].items()
        if k.startswith("models/visual_clause_boundary/")
        or k.startswith("ilm/visual_lm/")
    }
    for k, h in bindings.items():
        require(sha(ROOT / k) == h, "Changed released component " + k)
    writer = CoordinationEndpointWriter.load(MODEL)
    boundary = ClauseBoundaryWriter(BOUNDARY, "learned")
    nonces = tuple(map(render, ("Zorvex", "Velorin")))
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        with ZipFile(stage / "answers.zip", "x") as z, packed(
            stage / "emissions.jsonl.gz"
        ) as ledger:
            z.comment = CREDIT.encode()
            images = Images(z)

            def emit(words):
                h = images.add(picture(words))
                with Image.open(BytesIO(z.read(h + ".png"))) as page:
                    require(
                        tuple(source_words(page)) == tuple(words), "Source PNG mismatch"
                    )
                    groups, plan, bmeta = replies(writer, boundary, page)
                answers = {}
                for arm, g in groups.items():
                    a = images.add(render_answer(g))
                    require(
                        tuple(map(tuple, groups_from_png(z.read(a + ".png"))))
                        == tuple(map(tuple, g)),
                        "Answer PNG mismatch",
                    )
                    answers[arm] = a
                return dict(source=h, arms=answers, plan=plan, boundary=bmeta)

            ids = set()
            for loc, words in data.inputs():
                require(loc["id"] not in ids, "Duplicate source")
                ids.add(loc["id"])
                token = next(w for w in nonces if w not in words)
                changed = (*words[:1], token, *words[2:])
                ledger.write(
                    line(
                        dict(
                            id=loc["id"],
                            row=loc["row"],
                            offset=loc["offset"],
                            length=loc["length"],
                            original=emit(words),
                            changed=emit(changed),
                            nonce_sha256=sha256(token).hexdigest(),
                        )
                    )
                )
            require(len(ids) == 512, "Incomplete held cohort")
            words, _, _ = band_case()
            band = emit(words)
            expected = None if fit["band_plan"] is None else tuple(fit["band_plan"])
            require(
                band["source"] == sha(BAND) and band["plan"] == expected,
                "Band save/reload failure",
            )
        files = {f: sha(stage / f) for f in ("answers.zip", "emissions.jsonl.gz")}
        save(
            stage / "freeze.json",
            dict(
                pages=len(ids),
                emissions=3 * (2 * len(ids) + 1),
                band=band,
                files=files,
                fit_sha256=sha(OUT / "fit.json"),
                model_sha256=sha(MODEL),
                boundary_bindings=bindings,
                preparation_sha256=sha(OUT / "data/preparation.json"),
                script_sha256=sha(Path(__file__)),
                cli_sha256=sha(ROOT / "scripts/write_coordination_endpoint.py"),
                seconds=monotonic() - start,
                resources=resources(),
                attribution=CREDIT,
            ),
        )
        for name in (*files, "freeze.json"):
            (stage / name).rename(OUT / name)
    print("Frozen held originals, changed sources, and development band", flush=True)


if __name__ == "__main__":
    freeze()
