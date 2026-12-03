"""Put the article's reference list in order of first citation (main text, Methods, Supplementary Information).

The list is written by hand inside article.tex; run this after changing where something is cited.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    art = (HERE / "article.tex").read_text()
    a = art.index("\\begin{thebibliography}")
    a = art.index("\n", a) + 1
    b = art.index("\\end{thebibliography}")
    items = [x for x in re.split(r"(?=\\bibitem\{)", art[a:b]) if x.strip()]
    key = lambda x: re.match(r"\\bibitem\{([^}]*)\}", x).group(1)
    reading = (HERE / "main_text.tex").read_text() + art[:a] + (HERE / "supplement.tex").read_text()
    seen = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", reading):
        for k in m.group(1).split(","):
            if k.strip() not in seen:
                seen.append(k.strip())
    have = {key(x): x.rstrip("\n") + "\n" for x in items}
    missing = [k for k in seen if k not in have]
    assert not missing, missing
    order = [k for k in seen if k in have] + [k for k in have if k not in seen]
    (HERE / "article.tex").write_text(art[:a] + "".join(have[k] for k in order) + art[b:])
    print(len(order), "references;", len(have) - len([k for k in have if k in seen]), "never cited")


if __name__ == "__main__":
    main()
