"""Run a learned span grammar on aligned word images, including new source ink."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import read_runs
from ilm.visual_lm.visual_span_grammar import SpanGrammar

MODEL = Path(__file__).resolve().parents[2] / "models/visual_span_grammar"


def save_literals(path, handles, word_ink):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for handle in sorted(handles):
            archive.writestr(
                ZipInfo(f"{handle}.ink"), word_ink(handle), compress_type=ZIP_DEFLATED
            )


class SpanImageWriter:
    def __init__(self, directory=MODEL):
        directory = Path(directory)
        self.grammar = SpanGrammar.load(directory / "grammar.json")
        with ZipFile(directory / "literals.zip") as archive:
            self.literals = {
                int(Path(name).stem): archive.read(name) for name in archive.namelist()
            }
        self.address = {ink: handle for handle, ink in self.literals.items()}
        if len(self.address) != len(self.literals) or set(self.literals) != set(
            self.grammar.literal_ids()
        ):
            raise ValueError("The grammar and its literal word images disagree")
        self.first_new = max(self.literals, default=-1) + 1

    def answer(self, page, arm="flexible"):
        words = [word for line in read_runs(page) for word in line]
        if not words:
            raise ValueError("Supply a page containing at least one pictured word")
        local, new_words, ids = {}, {}, []
        for word in words:
            handle = self.address.get(word)
            if handle is None:
                if word not in local:
                    local[word] = self.first_new + len(local)
                    new_words[local[word]] = word
                handle = local[word]
            ids.append(handle)
        groups, rule = self.grammar.write(ids, arm)
        ink = [
            [new_words[w] if w in new_words else self.literals[w] for w in g]
            for g in groups
        ]
        return render_answer(ink), rule
