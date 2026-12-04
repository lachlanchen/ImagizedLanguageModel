from io import BytesIO
import hashlib

import numpy as np
from PIL import Image, ImageDraw
import torch

from ilm.seal_gloss import canonical, optical, short_gloss
from ilm.seal_gloss_reader import SealEncoder, SealReader


def glyph(offset):
    image = Image.new("L", (43, 68), 255)
    draw = ImageDraw.Draw(image)
    draw.line([(8, 5), (18 + offset, 29), (36, 60)], fill=0, width=3)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_optical_inputs_and_definition_boundary():
    assert short_gloss("大也。从一不聲。") == "大也"
    assert short_gloss("大，大也。") is None
    assert short_gloss("天帝之元氣也。") is None
    for source in [glyph(3), glyph(9)]:
        mask = canonical(source)
        assert mask.dtype == np.uint8 and mask.shape == (48,48) and set(np.unique(mask)) == {0,1}
        assert abs(np.linalg.norm(optical(mask)) - 1) < 1e-6
    assert not canonical(Image.new("L",(28,10),255)).any()


def test_gallery_eligibility_ties_and_closed_answers():
    torch.set_num_threads(1)
    torch.manual_seed(43)
    encoder = SealEncoder().eval()
    src = glyph(1)
    masks = np.stack([canonical(src), canonical(glyph(2)), canonical(glyph(2)), canonical(glyph(10))])
    heads = ["甲","丙","乙","丁"]
    hashes = [hashlib.sha256(m.tobytes()).hexdigest() for m in masks]
    rows = [dict(ref=str(i),head=h,canonical_sha256=s,closed=(i == 3)) for i,(h,s) in enumerate(zip(heads,hashes))]
    entries = {h:dict(id=i,gloss=h+"也",text=h+"也。") for i,h in enumerate(heads)}
    with torch.inference_mode():
        embedding = encoder(torch.from_numpy(masks[:,None]).float()).numpy()
    reader = SealReader(encoder,dict(rows=rows,entries=entries,frequency="丁"),
                        np.packbits(masks.reshape(4,-1),axis=1),np.stack([optical(m) for m in masks]),embedding)
    output = reader.read(src)
    assert output["excluded"] == 1
    assert output["arms"]["closed_learned"]["head"] == "丁"
    assert output["arms"]["open_pixel"]["ref"] == "1"
    assert output["arms"]["open_learned"]["ref"] == output["arms"]["open_shuffled"]["ref"]
    assert output["arms"]["open_shuffled"]["head"] != output["arms"]["open_learned"]["head"]
    assert all(v["head"] is None for v in reader.read(Image.new("L",(1,1),255))["arms"].values())
