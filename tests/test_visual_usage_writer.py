import tempfile
import unittest
from pathlib import Path

import torch
from ilm.visual_lm.usage_writer import (
    BOS,
    END,
    OFFSET,
    Config,
    Inventory,
    Writer,
    image_from_ink,
    key,
    pad,
    read_image,
    source,
    evaluate_queries,
)
from scripts.train_visual_usage import Bank, STEPS, WARMUP, loss, rate


class VisualUsageTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        self.raw = [bytes([i]) * 1024 for i in range(7)]
        keys = list(map(key, self.raw))
        self.rows = [
            dict(
                head=(keys[0],),
                example=(keys[i],),
                gloss=(keys[3 + i],),
                translation=None,
            )
            for i in (1, 2)
        ]
        self.bank_inv = Inventory.from_training(self.rows, dict(zip(keys, self.raw)))
        self.bank = Bank(self.rows, self.bank_inv)
        self.net = Writer(self.bank_inv, Config(16, 2, 1, 24, 0.0, 256))

    def test_pixel_roundtrip_and_unseen(self):
        image = image_from_ink([self.raw[0], self.raw[6]])
        keys, palette = read_image(image)
        self.bank_inv.add(keys, palette)
        self.net.update_ink(self.bank_inv)
        ids = self.bank_inv.ids_of(keys)
        end = pad([(ids[1], END)], "cpu")
        sums, n = self.net.costs(pad([source(ids, ())], "cpu"), end)
        self.assertGreater(float(sums.detach()), 5600.0)
        self.assertEqual(int(n), 2)
        self.assertEqual(image_from_ink([]).size, (1, 32))

    def test_training_cycle_and_recovery(self):
        self.assertEqual(rate(WARMUP), 0.0006)
        self.assertAlmostEqual(rate(STEPS), 0.00006)
        for step in range(1, 5):
            kind, rows = self.bank.task(step)
            val, events = loss(self.net, kind, rows)
            val.backward()
            self.assertTrue(torch.isfinite(val))
            self.assertGreater(float(self.net.eye.weight.grad.norm()), 0.0)
            self.assertGreater(int(events), 0)
        saved = self.bank.snapshot()
        other = Bank(self.rows, self.bank_inv)
        import copy

        other.restore(copy.deepcopy(saved))
        for step in range(5, 17):
            self.assertEqual(other.task(step), self.bank.task(step))

    def test_teacher_forcing_restores_and_free_uses_native_tiles(self):
        self.net.eval()
        h, x, z, _ = self.bank.rows[0]
        query = pad([source(h, x)], "cpu")
        mem, mask = self.net.encode(query)
        prefixes = pad([(BOS, *x), (BOS, *h)], "cpu")
        out = self.net.decode(mem.repeat(2, 1, 1), mask.repeat(2, 1), prefixes)
        torch.testing.assert_close(out[0, 0], out[1, 0])
        with torch.no_grad():
            self.net.out.weight.zero_()
            self.net.out.bias.zero_()
            self.net.out.bias[1] = 3
        seq, stop = self.net.free(query, 3)[0]
        self.assertEqual((len(seq), stop), (3, "cap"))
        self.assertEqual(
            read_image(image_from_ink([self.bank_inv.blobs[i - OFFSET] for i in seq]))[
                0
            ],
            (key(self.bank_inv.blobs[seq[0] - OFFSET]),) * 3,
        )
        with torch.no_grad():
            self.net.out.bias[0] = 4
        with tempfile.TemporaryDirectory() as tmp:
            self.net.save(Path(tmp), self.bank_inv)
            restored, _ = Writer.load(tmp)
            result = evaluate_queries(restored, [(h, x), (h, h)], [[z, z], [z, z]])
            self.assertEqual(result[0]["free"], ([], "eos"))
            self.assertEqual(result[0]["head_only"], result[1]["head_only"])
            self.assertEqual(result[0]["calibrated"], [0.0, 0.0])
