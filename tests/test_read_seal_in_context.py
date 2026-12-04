from hashlib import sha256
from io import BytesIO

from PIL import Image
import pytest

from scripts.read_seal_in_context import candidate_cells


def test_strips_use_native_ink_and_require_the_fixed_final_cell():
    im = Image.new("L", (64,32), 255)
    im.putpixel((0,0), 0)
    im.putpixel((33,0), 127)
    b = BytesIO()
    im.save(b,format="PNG")
    body = sha256(bytes([255]) + bytes(1023)).hexdigest()
    ending = sha256(bytes([0,128]) + bytes(1022)).hexdigest()
    assert candidate_cells(b.getvalue(), ending) == [body]
    with pytest.raises(ValueError):
        candidate_cells(b.getvalue(), body)
