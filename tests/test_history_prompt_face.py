import numpy as np

from ilm.visual_lm.prompt_face import PromptFaceNormalizer


def test_identity_translation_and_rejection():
    bank = np.zeros((2, 32, 32), np.uint8)
    bank[0, 4:26, 9:11] = 255
    bank[1, 7:9, 2:29] = 200
    reader = PromptFaceNormalizer(bank)
    novel = np.eye(32, dtype=np.uint8) * 255
    sample = np.stack([bank[0], bank[1], np.roll(bank[0], 2, axis=1), bank[0] * 0, novel])
    assert np.array_equal(reader(sample), np.stack([bank[0], bank[1], bank[0], sample[3], novel]))
