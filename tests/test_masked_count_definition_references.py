from io import BytesIO
from zipfile import ZipFile

import pytest
from scripts.etym import masked_count_definition_references as ref


def test_other_split_must_also_authenticate():
    from ilm import derivative_ink as ink

    sources = []
    outputs = []
    buf = BytesIO()
    with ZipFile(buf, "w") as images:
        for split in ("dev", "test"):
            raw = ink.source("relock", "lock", "re-", "a fastening")
            source = ref.digest(raw)
            if split == "dev":
                images.writestr(source + ".png", raw)
            answer = ink.answer(split)
            address = ref.digest(answer)
            images.writestr(address + ".png", answer)
            identity = dict(id=split, group=split, split=split, ordinal=0)
            sources.append(dict(**identity, source=source, png=raw))
            outputs.append(
                dict(
                    **identity,
                    source=source,
                    arms={
                        k: dict(png=address, length=1, text=split, stop="eos")
                        for k in ref.ARMS
                    },
                )
            )
    with ZipFile(buf) as images:
        ref.verify_outputs(sources, sources, outputs, images)
        outputs[1]["arms"]["left"]["png"] = ref.digest(b"wrong")
        with pytest.raises(KeyError):
            ref.verify_outputs(sources, sources, outputs, images)
        del outputs[1]["arms"]["left"]
        with pytest.raises(ValueError, match="Missing writer output"):
            ref.verify_outputs(sources, sources, outputs, images)
