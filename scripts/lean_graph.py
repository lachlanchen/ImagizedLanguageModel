"""Dependency graph of the machine-checked theory (formal/ilm_theory) for the
visualization: every theorem and lemma, its module, docstring, statement, and
the other results its proof cites. Also marks which results the axiom audit
lists. Writes references/evidence/dynamics/lean_graph.json.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "formal/ilm_theory/IlmTheory"
AUDIT = ROOT / "references/evidence/ilm_theory_axioms.txt"
OUT = ROOT / "references/evidence/dynamics/lean_graph.json"
MODULES = ["Information", "Tilt", "Superposition", "Specimen", "Autonomy", "Intervention", "Induction", "Dynamics", "Memory", "SideInformation", "Counts", "Sufficiency", "Recognition", "Efficiency", "Chronology", "Decoding", "Composition", "Associative", "Invariance", "PageImage", "Eye", "Line", "Slant", "PageDecides", "Camera", "Layers", "Gist", "Mixer", "Compact", "Passage", "Beside", "Field", "Graph", "Requests", "Attention", "Reply", "Absence", "Binding", "Operators", "Free", "Exchange", "Routes", "SpanEnd", "OpeningChoice", "Selector"]
COMMAND = re.compile(r"^(theorem|lemma)[ \t]+([A-Za-z_][\w.']*)|"
                     r"^(namespace|section|end)(?:[ \t]+([\w.']+))?[ \t]*$", re.M)


def declarations(text):
    scopes = []
    for match in COMMAND.finditer(text):
        if match[1]:
            yield match, ".".join([s for s in scopes if s] + [match[2]])
        elif match[3] == "end":
            scopes.pop()
        else:
            scopes.append(match[4] if match[3] == "namespace" else None)


def main():
    nodes, bodies, qualified = [], {}, {}
    for mod in MODULES:
        text = (SRC / f"{mod}.lean").read_text()
        decls = list(declarations(text))
        for i, (m, full_name) in enumerate(decls):
            start = m.start()
            end = decls[i + 1][0].start() if i + 1 < len(decls) else len(text)
            chunk = text[start:end]
            # trim the next declaration's docstring or section comments from this chunk
            for marker in ("\n/--", "\n/-!", "\nnoncomputable def", "\ndef ", "\nend ", "\nvariable", "\nopen "):
                k = chunk.find(marker)
                if k > 0:
                    chunk = chunk[:k]
            sig, _, proof = chunk.partition(":=")
            doc = ""
            before = text[:start].rstrip()
            if before.endswith("-/"):
                j = before.rfind("/--")
                if j >= 0 and "/-!" not in before[j:]:
                    doc = " ".join(before[j + 3 : -2].split())
            name = m.group(2)
            qualified[mod, name] = full_name
            nodes.append(dict(id=name, module=mod, kind=m.group(1), doc=doc,
                              statement=" ".join(sig.split())[:600]))
            bodies[name] = proof
    names = {n["id"] for n in nodes}
    short = {}
    for n in names:
        short.setdefault(n.split(".")[-1], n)
    edges = []
    for n in nodes:
        used = set()
        for tok in re.findall(r"[A-Za-z_][\w.']*", bodies[n["id"]]):
            t = tok.split(".")[-1] if tok not in names else tok
            target = tok if tok in names else short.get(t)
            if target and target != n["id"]:
                used.add(target)
        for u in sorted(used):
            edges.append(dict(source=u, target=n["id"]))
    audited = {m.group(1) for m in re.finditer(r"'(IlmTheory\.[\w.']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",
                                               AUDIT.read_text()) if "sorryAx" not in (m.group(2) or "")}
    for n in nodes:
        n["audited"] = qualified[n["module"], n["id"]] in audited
    clean = "sorryAx" not in AUDIT.read_text()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(nodes=nodes, edges=edges, audited=len(audited), sorry_free=clean,
                                   modules=MODULES), indent=1, ensure_ascii=False) + "\n")
    print(len(nodes), "results,", len(edges), "citations,", len(audited), "audited, sorry-free:", clean)


if __name__ == "__main__":
    main()
