"""Read a fixed-typeface pictured passage using ILM or a Qwen fallback."""
import argparse
import json
from pathlib import Path
import sys

import torch

from scripts.read_page_questions import PreparedPage, load, read_image
from scripts.train_typeface_writer import Face, FACES
from scripts.read_optical_role import digest

ROOT=Path(__file__).resolve().parents[1]
RESERVATION=ROOT/"references/evidence/visual_reader_fallback/reservation.json"


class GlyphAtlas:
    def __init__(self,face):
        self.glyphs={}
        for code in range(32,127):
            word=chr(code)
            tile=face(word)
            if tile in self.glyphs:
                raise ValueError(f"Ambiguous atlas for {word!r}")
            self.glyphs[tile]=word

    def decode(self,cells):
        try:
            return "".join(self.glyphs[cell.tobytes()] for cell in cells).rstrip(" ")
        except KeyError as exc:
            raise ValueError("The Qwen and text-output routes require the registered printable English typeface") from exc


class PageReader:
    def __init__(self,checkpoint,device,threshold,face=None):
        self.net,self.encoder=load(device)
        self.atlas=GlyphAtlas(face or Face(FACES[0]))
        self.checkpoint=checkpoint
        self.device=device
        self.threshold=threshold
        self.language_model=None

    def load_qwen(self):
        if self.language_model is None:
            project=ROOT/"RadialSpacesLearning"
            if not (project/"radial/reading.py").is_file():
                raise ValueError("Initialize the RadialSpacesLearning submodule first")
            if str(project) not in sys.path:
                sys.path.insert(0,str(project))
            from radial.reading import Reader
            from research.chat_assets import WEIGHTS
            if digest(self.checkpoint/"model.safetensors")!=WEIGHTS:
                raise ValueError("Unexpected Qwen checkpoint")
            self.language_model=Reader(self.checkpoint,self.device)
        return self.language_model

    @torch.inference_mode()
    def answer(self,page_png,question_png,mode="hybrid"):
        if mode not in ("native","qwen","hybrid"): raise ValueError("Unknown reader")
        page=read_image(page_png,None)
        question=read_image(question_png,None)
        confidence=None
        if mode!="qwen":
            prepared=PreparedPage(self.net,self.encoder,page)
            cells,bounds,confidence=prepared.answer_with_confidence(question)
            if mode=="native" or confidence>=self.threshold:
                return dict(text=self.atlas.decode(cells),route="native",bounds=bounds,confidence=confidence,stop="span")
        language_model=self.load_qwen()
        from radial.bounded import answer
        response=answer(language_model,self.atlas.decode(page),self.atlas.decode(question),"base")
        return dict(text=response["text"],route="qwen",bounds=None,confidence=confidence,stop=response["stop"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passage",type=Path,required=True)
    parser.add_argument("--question",type=Path,required=True)
    parser.add_argument("--qwen",type=Path,default=Path(".local/qwen3-06b"))
    parser.add_argument("--mode",choices=("native","qwen","hybrid"),default="hybrid")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(1)
    threshold=json.loads(RESERVATION.read_text())["threshold"]
    reader=PageReader(args.qwen,args.device,threshold)
    print(json.dumps(reader.answer(args.passage,args.question,args.mode),ensure_ascii=False))


if __name__=="__main__": main()
