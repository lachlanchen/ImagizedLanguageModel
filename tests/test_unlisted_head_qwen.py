import base64
import json

import pytest

from ilm import derivative_ink as ink
from scripts import plan_unlisted_page_qwen as plan


def test_wire_reuse_matches_missing_page_and_exact_original_bytes():
    bank = {}

    def put(raw):
        key = plan.wire.digest(raw)
        bank[key] = raw
        return key

    a = put(ink.answer("starkly"))
    b = put(ink.answer("aloft"))
    page = put(ink.source("aloft", "loft", "a-", "sample sense"))
    heads = []
    pages = []
    bodies = {}
    for i, (h, p) in enumerate(((a, None), (b, page), (b, page))):
        body = plan.heads.head_request(bank[h])
        key = plan.wire.digest(body)
        bodies[key] = body
        case = dict(id=str(i), group=str(i), split="dev", ordinal=i, head_png=h)
        heads.append(dict(case, request_sha256=key))
        pages.append(
            dict(case, page_png=p, page_status="ok" if p else "analysis_abstained")
        )
    rows, physical, payloads = plan.allocate(heads, pages, bodies, bank.__getitem__)
    assert len(rows) == len(physical) == len(payloads) == 3
    assert (
        rows[0]["arms"]["page"]["physical_id"] == rows[0]["arms"]["head"]["physical_id"]
    )
    assert (
        rows[0]["arms"]["page"]["head_fallback"] and rows[0]["arms"]["page"]["reused"]
    )
    assert rows[2]["arms"]["head"]["reused"] and rows[2]["arms"]["page"]["reused"]
    for index, (expected, image, system) in enumerate(
        (
            (bodies[heads[0]["request_sha256"]], bank[a], plan.heads.HEAD_INSTRUCTION),
            (bodies[heads[1]["request_sha256"]], bank[b], plan.heads.HEAD_INSTRUCTION),
            (
                plan.heads.earlier.request(bank[page]),
                bank[page],
                plan.heads.earlier.SYSTEM,
            ),
        )
    ):
        body = payloads[physical[index]["request_member"]]
        assert body == expected
        req = json.loads(body)
        m = req["messages"]
        assert (
            m[0]["content"] == system
            and m[1]["content"] == ""
            and len(m[1]["images"]) == 1
        )
        assert base64.b64decode(m[1]["images"][0]) == image
    with pytest.raises(ValueError, match="Detached"):
        plan.allocate(heads, list(reversed(pages)), bodies, bank.__getitem__)
    pages[0]["page_status"] = "ok"
    with pytest.raises(ValueError, match="status"):
        plan.allocate(heads, pages, bodies, bank.__getitem__)
