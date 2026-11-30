"""Pack the article, proofs, results, code, model and dataset into one zip.

Writes data/ILM_bundle.zip (data/ is ignored by git; the bundle holds files
parsed from copyrighted books and is for the owner).
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/ILM_bundle.zip"
TOP = "ILM_bundle_2026-11-30"
STORED = {".gz", ".parquet", ".png", ".pdf", ".npz", ".safetensors", ".zip"}
SCRIPTS = ["e1*.py", "e2*.py", "etym/*.py", "train_zh_*.py", "train_cross_era.py", "train_cuneiform.py", "train_ptlm.py", "train_token_lm.py",
           "evaluate_ptlm.py", "prepare_zh_glyph.py", "prepare_evobc.py", "prepare_cuneiform.py", "prepare_ptlm*.py", "summarize_e4.py",
           "summarize_e6.py", "summarize_ptlm_efficiency.py", "summarize_frontier.py", "gate_auc.py", "prune_ptlm_memory.py", "build_mkn_memory.py",
           "analyze_morphology_e5.py", "extract_dynamics_v3.py", "lean_graph.py", "build_theory_visual.py", "build_eras_block.py",
           "write_e19_result.py", "make_bundle.py", "run_queue.sh"]
DOCS = ["ptlm_*", "ilm_*theory*", "ilm_etymology_protocol*", "ilm_first_principles_*", "ilm_multiform_protocol*", "ilm_u_protocol*", "zh_*",
        "cuneiform_protocol*", "counts_cache_induction_*", "cross_era_*", "word_discovery_protocol*", "contextual_reading_*", "sound_in_shape_*",
        "chronology_from_shape_*", "learning_curve_law_*", "shape_classes_*", "type_consistent_reading_*", "word_origin_ilm_dataset_plan*"]
EVIDENCE = ["e4_zh", "e11b_zh", "e11_zh", "e12_zh", "e13_cuneiform", "e14", "e15_zh", "e17_cross_era", "e18_word_discovery", "e19_contextual_reading",
            "e20_sound_in_shape", "e21_chronology", "e22_learning_curve_law", "e23_shape_classes", "e24_type_consistent_reading", "dynamics",
            "ptlm_efficiency", "ptlm_v1", "ptlm_v2", "ptlm_v3", "ptlm_v3p", "ptlm_v4", "frontier.json", "ilm_theory_axioms.txt"]


def main():
    files = {}

    def add(src, dest):
        src = Path(src)
        if src.is_file():
            files[f"{TOP}/{dest}"] = src

    def tree(src, dest, keep=lambda p: True):
        src = Path(src)
        for p in sorted(src.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".lake" not in p.parts and keep(p):
                add(p, f"{dest}/{p.relative_to(src).as_posix()}")

    add(ROOT / "publication/ilm-theory/BUNDLE.md", "README.md")
    tex_junk = {".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".fls", ".fdb_latexmk"}
    tree(ROOT / "publication/ilm-theory/nature", "1_article_nature", lambda p: p.suffix not in tex_junk)
    tree(ROOT / "publication/ilm-theory", "2_theory_paper",
         lambda p: p.suffix not in tex_junk and not {"nature", "visual"} & set(p.relative_to(ROOT / "publication/ilm-theory").parts) and p.name != "BUNDLE.md")
    tree(ROOT / "publication/ilm-theory/visual", "3_interactive_page")
    tree(ROOT / "formal/ilm_theory", "4_proofs_lean")
    add(ROOT / "references/evidence/ilm_theory_axioms.txt", "4_proofs_lean/ilm_theory_axioms.txt")
    for pat in DOCS:
        for p in sorted((ROOT / "references").glob(pat)):
            add(p, f"5_results/references/{p.name}")
    for name in EVIDENCE:
        p = ROOT / "references/evidence" / name
        if p.is_dir():
            tree(p, f"5_results/evidence/{name}", lambda q: q.suffix in {".json", ".txt", ".md", ".log", ".tsv"} and q.stat().st_size < 3_000_000)
        else:
            add(p, f"5_results/evidence/{name}")
    tree(ROOT / "ilm", "6_code/ilm", lambda p: p.suffix == ".py")
    for pat in SCRIPTS:
        for p in sorted((ROOT / "scripts").glob(pat)):
            add(p, f"6_code/scripts/{p.relative_to(ROOT / 'scripts').as_posix()}")
    for name in ("test_reader.py", "test_ptlm.py", "test_e14.py"):
        add(ROOT / "tests" / name, f"6_code/tests/{name}")
    tree(ROOT / "models/reader_zh", "7_model/reader_zh")
    tree(ROOT / "models/e17_cross_era", "7_model/e17_cross_era")
    tree(ROOT / "datasets/ilm_etym", "8_dataset_ilm_etym")
    tree(ROOT / "data/etym/private", "8_dataset_ilm_etym/private")
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as z:
        for dest, src in sorted(files.items()):
            z.write(src, dest, compress_type=zipfile.ZIP_STORED if src.suffix in STORED else zipfile.ZIP_DEFLATED, compresslevel=9)
    by = {}
    for dest, src in files.items():
        top = dest.split("/")[1]
        by[top] = by.get(top, 0) + src.stat().st_size
    print(len(files), "files;", {k: f"{v / 2 ** 20:.1f} MB" for k, v in sorted(by.items())}, "zip", f"{OUT.stat().st_size / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
