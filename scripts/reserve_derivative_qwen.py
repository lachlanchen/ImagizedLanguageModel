"""Freeze each original image and exact zero-temperature request before fitting."""

import base64
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from ilm import derivative_ink as ink
from scripts import write_tla_glossary as wire
from scripts.etym import affix_definition_data as data

PUBLIC = data.QWEN
WORK = data.ROOT / "artifacts/visual_derivative_qwen"
PROTOCOL = data.ROOT / "references/visual_derivative_qwen_protocol.md"
RES_SHA = "ddb3ffb68e66ff37994900fbd69ecd6e7002720f9c9ceee925b6f9c49ad614c4"
SYSTEM = "The image shows four rows: a derived English word, its base word, its affix, and a definition of the base. Give a brief, complete English dictionary definition of the derived word. Give only the definition."
OPTIONS = dict(
    temperature=0, seed=20261212, num_ctx=32768, num_predict=256, num_thread=2
)


def request(png):
    return wire.compact(
        dict(
            model=wire.TAG,
            stream=False,
            keep_alive="15m",
            options=OPTIONS,
            messages=[
                dict(role="system", content=SYSTEM),
                dict(
                    role="user",
                    content="",
                    images=[base64.b64encode(png).decode("ascii")],
                ),
            ],
        )
    )


def reserve():
    res = data.read(data.RESERVATION, RES_SHA)
    data.check(
        res["preparation_sha256"] == data.PREPARATION_SHA256, "Wrong source preparation"
    )
    cases = []
    buf = BytesIO()
    with ZipFile(buf, "w") as bank:
        for split in data.SPLITS:
            selected = res["cases"][split]
            rows = list(data.inputs(split))
            data.check(
                len(selected) == len({r["group"] for r in selected}) == 24,
                "Incomplete family panel",
            )
            for row in selected:
                src = rows[row["ordinal"]]
                fields = {k: src[k] for k in ink.FIELDS}
                png = ink.source(**fields)
                data.check(
                    row["split"] == split
                    and all(row[k] == src[k] for k in ("id", "group", "source"))
                    and src["source"] == data.digest(png)
                    and ink.read_source(png) == fields,
                    "Changed source",
                )
                body = request(png)
                name = f"{len(cases)+1:03d}.request.json"
                bank.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
                cases.append(
                    dict(row, request_member=name, request_sha256=data.digest(body))
                )
    raw = buf.getvalue()
    wire.immutable(PUBLIC / "requests.zip", raw)
    paths = (
        data.RECEIPT,
        data.RESERVATION,
        PROTOCOL,
        Path(__file__).resolve(),
        Path(ink.__file__),
        Path(wire.__file__),
    )
    plan = dict(
        cases=cases,
        model=wire.TAG,
        manifest_sha256=wire.MANIFEST_SHA,
        system=SYSTEM,
        options=OPTIONS,
        requests_sha256=data.digest(raw),
        bindings={str(p.relative_to(data.ROOT)): data.sha(p) for p in paths},
    )
    wire.immutable(PUBLIC / "requests.json", wire.compact(plan))
    print(data.sha(PUBLIC / "requests.json"), len(cases))


if __name__ == "__main__":
    reserve()
