import base64
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image

from scripts import compare_seal_gloss_qwen as panel
from scripts.compare_qwen_fresh_translation import raw_fields


def test_family_selection_and_order_are_source_only():
    rows = [
        dict(
            id=str(i),
            member=str(i),
            source=str(i),
            group=str(i // 2),
            family=str(i // 2),
            split="dev",
        )
        for i in range(70)
    ]
    expected = {}

    def rank(r):
        return sha256(b"seal-gloss-qwen-v1|dev|" + r["id"].encode()).digest()

    for r in sorted(rows, key=rank):
        expected.setdefault(r["group"], r["id"])
    result = panel.pick("dev", list(reversed(rows)))
    assert [r["id"] for r in result] == list(expected.values())[:24]


def test_request_contains_only_the_exact_jpeg_and_fixed_instruction():
    buf = BytesIO()
    Image.new("RGB", (12, 10), (20, 20, 20)).save(buf, format="JPEG")
    raw = buf.getvalue()
    payload = json.loads(panel.request(raw))
    assert payload["messages"] == [
        dict(role="system", content=panel.SYSTEM),
        dict(role="user", content="", images=[base64.b64encode(raw).decode()]),
    ]
    assert payload["options"] == panel.OPTIONS


def test_raw_capped_empty_and_failed_responses_remain_separate():
    core = SimpleNamespace(raw_fields=raw_fields)
    for reason, text, status, stop in (
        ("length", " 反也。\n", "ok", "cap"),
        ("stop", "", "ok", "eos"),
        (None, "", "error", "failed"),
    ):
        raw = (
            json.dumps(dict(message={"content": text}, done_reason=reason)).encode()
            if status == "ok"
            else b"bad gateway"
        )
        result, actual = panel.parse(
            dict(
                body64=base64.b64encode(raw),
                status=status,
                http=200 if status == "ok" else 502,
                error=None,
                seconds=0.1,
            ),
            core,
        )
        assert (result["stop"], result["text"], actual) == (stop, text, raw)
        assert result["eval_count"] is None
