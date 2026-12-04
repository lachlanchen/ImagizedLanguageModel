"""Translate a pictured TLA sentence using the registered local routing rule."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from ilm.visual_lm.tla_analogical_writer import EgyptianWriter, read_words
from ilm.visual_lm.tla_routing import selective_route


def student_decision(writer, source):
    answer = writer.predict(source, mode="edited")
    template = writer.template(answer["training_id"])
    return answer, selective_route(read_words(source), template["source"])


def local_translation(source, port):
    import requests
    from scripts import compare_tla_qwen as comparator

    address = f"http://127.0.0.1:{port}"
    qwen = comparator.old.previous
    with requests.Session() as client:
        client.trust_env = False
        tags = client.get(address + "/api/tags", timeout=5, allow_redirects=False)
        tags.raise_for_status()
        if not any(
            m["name"] == qwen.TAG and m["digest"] == qwen.MANIFEST_SHA
            for m in tags.json()["models"]
        ):
            raise ValueError(
                "The registered Qwen model is unavailable on this local server"
            )
        response = client.post(
            address + "/api/chat",
            json=comparator.payload(SimpleNamespace(png=source)),
            timeout=(5, 180),
            allow_redirects=False,
        )
        response.raise_for_status()
        record = response.json()
    if not record.get("done") or record.get("done_reason") not in ("stop", "length"):
        raise RuntimeError("The local inference response did not complete")
    text = record["message"]["content"]
    return qwen.render(text), dict(
        text=text,
        stop="eos" if record["done_reason"] == "stop" else "cap",
        prompt_eval_duration=record.get("prompt_eval_duration"),
        eval_duration=record.get("eval_duration"),
        model_sha256=qwen.MANIFEST_SHA,
    )


def translate(writer, source, port):
    answer, route = student_decision(writer, source)
    if route["branch"] == "learned":
        output = answer["png"]
        fields = dict(
            stop=answer["stop"], status=answer["status"], edit=answer["trace"]
        )
    else:
        output, fields = local_translation(source, port)
    return output, dict(
        source=sha256(source).hexdigest(),
        png=sha256(output).hexdigest(),
        route=route,
        training_id=answer["training_id"],
        **fields,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/tla_analogical_writer",
    )
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument(
        "--port", type=int, default=11434, help="Port of the local Ollama service"
    )
    args = p.parse_args()
    if (
        len({x.resolve() for x in (args.source, args.output, args.trace)}) != 3
        or not 0 < args.port < 65536
    ):
        p.error("Supply distinct input and output paths and a valid local port")
    output, trace = translate(
        EgyptianWriter.load(args.model), args.source.read_bytes(), args.port
    )
    args.output.write_bytes(output)
    args.trace.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
