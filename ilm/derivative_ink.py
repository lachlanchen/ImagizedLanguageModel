"""A four-field optical page and a native one-line definition surface."""
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FIELDS = ("head", "base", "affix", "base_gloss")
HEIGHT, WIDTH = 24, 16
ALPHABET = "".join(chr(i) for i in range(32,127))
FONTS = {
    "primary": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "alternate": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
}


@lru_cache(maxsize=2)
def atlas(face):
    font = ImageFont.truetype(FONTS[face],18)
    images = []
    for ch in ALPHABET:
        im = Image.new("L",(WIDTH,HEIGHT),255)
        ImageDraw.Draw(im).text((WIDTH//2,18),ch,font=font,anchor="ms",fill=0)
        images.append(np.asarray(im))
    images = np.stack(images)
    if len({g.tobytes() for g in images})!=len(ALPHABET):
        raise ValueError("The font has colliding glyphs")
    return images


def normalized(text):
    if any(c not in ALPHABET and not c.isspace() for c in text):
        raise ValueError("Unsupported character in printable English page")
    return " ".join(text.split())


def render(rows,face):
    rows = [normalized(row) for row in rows]
    width = max(1,max(map(len,rows)))
    tiles = atlas(face)
    page = np.full((len(rows)*HEIGHT,width*WIDTH),255,dtype=np.uint8)
    for j,row in enumerate(rows):
        if row:
            indices=np.frombuffer(row.encode("ascii"),np.uint8)-32
            page[j*HEIGHT:(j+1)*HEIGHT,:len(row)*WIDTH]=tiles[indices].transpose(1,0,2).reshape(HEIGHT,-1)
    out=BytesIO()
    Image.fromarray(page).save(out,format="PNG",compress_level=4)
    return out.getvalue()


def source(head,base,affix,base_gloss,face="primary"):
    return render([head,base,affix,base_gloss],face)


def answer(text):
    return render([text],"primary")


@lru_cache(maxsize=1)
def optical_reference():
    images=atlas("primary")
    exact={x.tobytes():ch for x,ch in zip(images,ALPHABET)}
    ink=(255-images).reshape(len(images),-1).astype(np.float32)
    ink/=np.maximum(np.linalg.norm(ink,axis=1,keepdims=True),1)
    return exact,ink


@lru_cache(maxsize=4096)
def read_glyph(raw):
    exact,prototypes=optical_reference()
    if raw in exact:
        return exact[raw]
    ink=(255-np.frombuffer(raw,np.uint8)).astype(np.float32)
    # The cosine denominator of the query is common to all candidate characters.
    scores=np.einsum("ij,j->i",prototypes,ink,optimize=False)
    return ALPHABET[int(scores.argmax())]


def read(png,count):
    with Image.open(BytesIO(png)) as im:
        if im.height!=HEIGHT*count or im.width<WIDTH or im.width%WIDTH:
            raise ValueError("Unexpected optical page geometry")
        data=np.asarray(im.convert("L"))
    blocks=data.reshape(count,HEIGHT,-1,WIDTH).transpose(0,2,1,3)
    return [normalized("".join(read_glyph(tile.tobytes()) for tile in row)) for row in blocks]


def read_source(png):
    return dict(zip(FIELDS,read(png,4),strict=True))


def read_answer(png):
    return read(png,1)[0]


FEATURES=145


@lru_cache(maxsize=40000)
def spelling(word):
    if not word:
        return np.zeros(FEATURES,dtype=np.float32)
    ix=np.frombuffer(word.encode("ascii"),np.uint8)-32
    native=255-atlas("primary")[ix]
    grid=native.transpose(1,0,2).reshape(HEIGHT,-1)
    pooled=np.asarray(Image.fromarray(grid).resize((16,6),Image.Resampling.BOX)).flatten()
    ends=native[[0,-1]].reshape(2,6,4,4,4).mean(axis=(2,4)).ravel()
    return np.r_[pooled/255,ends/255,min(len(word),32)/32].astype(np.float32)
