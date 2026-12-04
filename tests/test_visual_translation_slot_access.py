import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.translation_writer import AlignmentWriter, Translator
from scripts.diagnose_visual_translation_slot_access import with_slot
from scripts.write_visual_usage import png


def test_slot_replacement_keeps_only_registered_memory_positions():
    tiles = [bytes([v]) * 1024 for v in (32, 96)]
    inv = motor.Inventory(tiles, [motor.OFFSET])
    cfg = motor.Config(width=8, heads=2, ff=16, layers=1, dropout=0.0, max_len=12)
    runtime = Translator(AlignmentWriter(inv, cfg).eval(), inv)
    source = runtime.condition(png(motor.image_from_ink(tiles)))
    other = runtime.condition(png(motor.image_from_ink(tiles[::-1])))
    with torch.inference_mode():
        same = with_slot(runtime.model, source, source.vector, True)
        assert torch.equal(source.memory, same.memory) and torch.equal(
            source.mask, same.mask
        )
        replaced = with_slot(runtime.model, source, other.vector, True)
        assert torch.equal(replaced.memory[:, :-1], source.memory[:, :-1])
        assert torch.equal(replaced.memory[:, -1], other.memory[:, -1])
        alone = with_slot(runtime.model, source, other.vector, False)
        assert alone.memory.shape[1] == 1 and not alone.mask.any()
        assert torch.equal(alone.memory, other.memory[:, -1:])
