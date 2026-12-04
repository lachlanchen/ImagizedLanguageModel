import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from copy import deepcopy
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import save_file
from scripts.etym import affix_definition_data as data

from ilm import derivative_ink as ink
from ilm.derivative_mask_writer import Writer, Network
from scripts.measure_derivative_gpu_serving import (
    board_interval,
    check_answer,
    same_board_ratio,
    verify_exit,
)
from scripts.write_gpu_derivative import DeviceWriter, move_visible_feature


class NativeServingTests(unittest.TestCase):
    def test_four_pass_motor_on_cpu_with_copy_only_spelling(self):
        torch.manual_seed(647)
        net = Network(np.zeros((3, ink.FEATURES), np.float32), 2, width=16)
        with torch.no_grad():
            net.length.weight.zero_()
            net.length.bias.zero_()
            net.length.bias[4] = 10
            net.gate.weight.zero_()
            net.gate.bias.fill_(100)
            net.query.weight.zero_()
            net.key.weight.zero_()
        original = Writer(net, ["elm"], ["elm"])
        page = ink.source("oaken", "oak", "-en", "oak oak elm")
        cpu = original.predict(page)
        device = DeviceWriter(original, "cpu").predict(page)
        self.assertEqual(cpu, device)
        self.assertEqual(cpu["text"], "oak oak oak oak oak")
        self.assertEqual(cpu["stop"], "no_eos")
        self.assertEqual(len(cpu["trace"]["stages"]), 4)
        # A CPU NumPy spelling vector follows the optical layer's actual device.
        layer = torch.nn.Linear(5, 3, device="meta")
        self.assertEqual(
            move_visible_feature(layer, (torch.from_numpy(np.zeros(5)),))[
                0
            ].device.type,
            "meta",
        )

    def test_stop_and_image_gate_with_unaltered_trace(self):
        raw = ink.answer("")
        cpu = dict(
            png=sha256(raw).hexdigest(),
            text="",
            length=0,
            stop="eos",
            trace=dict(
                count=1,
                inserted_source_surfaces=[],
                stages=[dict(committed=[0], addresses=[0], p=[0.9])],
            ),
        )
        gpu = deepcopy(cpu)
        self.assertTrue(check_answer(gpu, raw, cpu, raw)["score_transfer"])
        gpu["stop"] = "no_eos"
        self.assertFalse(check_answer(gpu, raw, cpu, raw)["score_transfer"])
        gpu["stop"] = "eos"
        gpu["trace"]["stages"][0]["p"][0] = 0.91
        same = check_answer(gpu, raw, cpu, raw)
        self.assertTrue(same["score_transfer"])
        self.assertAlmostEqual(same["max_aligned_probability_difference"], 0.01)
        different = ink.answer("a")
        gpu.update(png=sha256(different).hexdigest(), text="a", length=1)
        self.assertFalse(check_answer(gpu, different, cpu, raw)["score_transfer"])

    def test_public_cpu_cli_on_first_fit_source(self):
        # Exercise the released disk format with a synthetic, untrained model.
        torch.manual_seed(985)
        src = next(data.train())
        page = ink.source(*(src[k] for k in ink.FIELDS))
        with TemporaryDirectory() as folder:
            temp = Path(folder)
            net = Network(np.zeros((3, ink.FEATURES), dtype=np.float32), 2)
            np.save(temp / "optics.npy", net.features.numpy(), allow_pickle=False)
            save_file(net.state_dict(), str(temp / "writer.safetensors"))
            table = dict(lexical=[src["base"]], output_count=1)
            (temp / "words.json.gz").write_bytes(
                gzip.compress(json.dumps(table).encode(), mtime=0)
            )
            files = {
                n: data.sha(temp / n)
                for n in ("words.json.gz", "optics.npy", "writer.safetensors")
            }
            (temp / "fit.json").write_text(json.dumps(dict(files=files)))
            original = Writer.load(temp).predict(page)
            (temp / "page.png").write_bytes(page)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_gpu_derivative",
                    "--device",
                    "cpu",
                    "--model",
                    str(temp),
                    "--source",
                    str(temp / "page.png"),
                    "--output",
                    str(temp / "out.png"),
                    "--trace",
                    str(temp / "trace.json"),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self.assertEqual((temp / "out.png").read_bytes(), original.pop("png"))
            self.assertEqual(json.loads((temp / "trace.json").read_bytes()), original)

    def test_cold_board_interval(self):
        first = dict(
            uuid="a", millijoules=100, monotonic_start_ns=0, monotonic_end_ns=2
        )
        end = dict(
            uuid="a", millijoules=1330, monotonic_start_ns=102, monotonic_end_ns=104
        )
        interval = board_interval(first, end, "a")
        self.assertAlmostEqual(interval["joules"], 1.23)
        self.assertAlmostEqual(interval["interval_min_seconds"], 100 / 1e9)
        self.assertIsNone(board_interval(first, end, "b")["joules"])
        self.assertIsNone(
            board_interval(first, dict(end, millijoules=9), "a")["joules"]
        )

    def test_wrong_board_unavailable_and_incomplete(self):
        native = dict(device="gpu-0", joules=10)
        qwen = dict(device="gpu-0", joules=50, server_context_completed=True)
        self.assertEqual(same_board_ratio(native, qwen, "gpu-0", True), 5.0)
        for other in (
            dict(qwen, device="gpu-1"),
            dict(qwen, joules=None),
            dict(qwen, server_context_completed=False),
        ):
            self.assertIsNone(same_board_ratio(native, other, "gpu-0", True))
        self.assertIsNone(same_board_ratio(native, qwen, "gpu-0", False))

    def test_wire_exit_required_after_unload(self):
        rec = dict(
            SERVICE_RESULT="success",
            EXIT_CODE="exited",
            EXIT_STATUS="0",
            unit="ilm-visual-derivative-qwen.service",
            native_sha256="n",
            qwen_sha256="q",
            INVOCATION_ID="a" * 32,
        )
        verify_exit(rec, "n", "q", "inactive")
        for changed, state in (
            ({}, "deactivating"),
            ({"EXIT_STATUS": "9"}, "inactive"),
            ({"native_sha256": "other"}, "inactive"),
        ):
            with self.assertRaises(ValueError):
                verify_exit(rec | changed, "n", "q", state)


if __name__ == "__main__":
    unittest.main()
