from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

from PIL import Image
import pytest

from scripts import freeze_visual_dictionary_writer as run


class Writer:
    def __init__(self, records):
        self.records = records

    def generate(self, head, usage):
        return self.records[usage]


def test_exchange_membership_and_control_integrity():
    strips = [run.cli.png(Image.new("L", (32, 32), x)) for x in (0, 80, 140)]
    keys = [sha256(b).hexdigest() for b in strips]
    head, x, y = keys
    first = run.cli.native(strips[1])[0]
    blank = run.cli.png(Image.new("L", (1, 32), 255))
    banks = dict(broad={first}, repeated=set(), prior=set(), retrieval=set())
    writers = {
        a: Writer({strips[1]: (strips[1], "eos", 1), strips[2]: (blank, "eos", 0)})
        for a in run.ARMS
    }
    original = BytesIO()
    saved = {"png": head, "length": 1, "stop": "eos", "verbatim_train": False}
    row = dict(
        id="h", head=head, examples=[dict(id=k, png=k, prior=saved) for k in (x, y)]
    )
    old = dict(
        id="h",
        head=head,
        examples=[
            dict(id=k, png=k, arms=dict(prior=saved, retrieval=saved)) for k in (x, y)
        ],
    )
    with ZipFile(original, "w") as z:
        for k, b in zip(keys, strips):
            z.writestr(k + ".png", b)
    with ZipFile(original) as inp, ZipFile(BytesIO(), "w") as out:
        records = run.generate([row], [old], writers, banks, inp, run.Archive(out))[0][
            "examples"
        ]
        assert records[0]["arms"]["broad"]["verbatim_train"]
        assert not records[0]["arms"]["repeated"]["verbatim_train"]
        assert records[0]["arms"]["exchanged"] == {
            **records[1]["arms"]["broad"],
            "donor_id": y,
        }
        assert records[0]["arms"]["exchanged"]["length"] == 0
    with ZipFile(original) as inp, ZipFile(BytesIO(), "w") as out:
        bad = dict(**old)
        bad["examples"] = list(reversed(old["examples"]))
        with pytest.raises(ValueError, match="usage"):
            run.generate([row], [bad], writers, banks, inp, run.Archive(out))
