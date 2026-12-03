"""Words of prose in the article's main text, section by section: figures and comments left out, citations
dropped, a number macro counted as one word.

    python3 count_words.py
"""
import re
from pathlib import Path

s = (Path(__file__).resolve().parent / "main_text.tex").read_text()
s = re.sub(r"\\begin\{figure\*\}.*?\\end\{figure\*\}", "", s, flags=re.S)
s = re.sub(r"(?m)(?<!\\)%.*$", "", s)
parts = re.split(r"\\head\{([^}]*)\}", s)
total = 0
for name, body in zip(["(opening)"] + parts[1::2], parts[0::2]):
    paragraphs = []
    for p in re.split(r"\n\s*\n", body):
        p = re.sub(r"\\cite\{[^}]*\}", "", p)
        p = re.sub(r"\\ifdefined\\[A-Za-z]+", "", p)
        p = re.sub(r"\\(ref|label)\{[^}]*\}", "X", p)
        p = re.sub(r"\\[A-Za-z]+", " W ", p)
        p = re.sub(r"[{}$~\\%]", " ", p)
        if p.split():
            paragraphs.append(len(p.split()))
    total += sum(paragraphs)
    print(f"{sum(paragraphs):5d}  {name}  {paragraphs}")
print(f"{total:5d}  in all")
