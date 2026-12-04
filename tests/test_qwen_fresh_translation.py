import base64
import json
from types import SimpleNamespace

from scripts import compare_qwen_fresh_translation as q


def test_pictured_request_carries_only_original_image_and_fixed_instruction():
    source = SimpleNamespace(id="one", png=b"unaltered", source_text="hidden reading")
    payload = q.request(source)
    assert payload["messages"] == [
        {"role": "system", "content": q.previous.PROMPT},
        {
            "role": "user",
            "content": "",
            "images": [base64.b64encode(source.png).decode()],
        },
    ]
    assert payload["options"] == dict(
        temperature=0, seed=20261212, num_ctx=32768, num_predict=256, num_thread=2
    )


def test_preserve_raw_whitespace_and_incomplete_status(tmp_path, monkeypatch):
    text = "  literal\n\n"
    raw = json.dumps(
        {"message": {"content": text}, "done": False, "done_reason": "length"}
    ).encode()
    source = SimpleNamespace(id="one", png=b"fixture")
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(
            content=raw, status_code=200, raise_for_status=lambda: None
        )

    monkeypatch.setattr(q.requests, "post", post)
    q.collect_one(source, tmp_path, "irrelevant", "binding")
    assert q.read(tmp_path / "record.json")["status"] == "incomplete"
    assert q.raw_fields((tmp_path / "http.bin").read_bytes())["text"] == text
    q.collect_one(source, tmp_path, "irrelevant", "binding")
    (tmp_path / "record.json").unlink()
    q.collect_one(source, tmp_path, "irrelevant", "binding")
    assert q.read(tmp_path / "record.json")["status"] == "interrupted"
    assert len(calls) == 1
