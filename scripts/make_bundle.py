"""Pack the article, proofs, results, code, model and dataset into one zip.

Writes data/ILM_bundle.zip (data/ is ignored by git; the bundle holds files
parsed from copyrighted books and is for the owner).
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/ILM_bundle.zip"
TOP = "ILM_bundle_2026-12-02"
STORED = {".gz", ".parquet", ".png", ".pdf", ".npz", ".safetensors", ".zip"}
SCRIPTS = ["span_end_from_partial_alignment.py", "selector_between_two_writers.py", "route_decision_sensitivity.py", "gpu/held_out_roster.py", "reviewer_agreement_and_fluency.py", "e5*.py", "e6*.py", "e7*.py", "measure_interactions_by_distance.py", "coverage_at_decisive_words.py", "judge_rule_made_targets.py", "freeze_word_graph_requests.py", "classify_unwritable_target_words.py", "collision_ceiling.py", "e66b_assemble.py", "e66_heldout_composition.py", "predict_matched_requests.py", "predict_request_fragments.py", "predict_origin_request_intents.py", "answer_with_located_request.py", "freeze_scope_ladder.py", "score_dictionary_stream_with_mixer.py", "operations_per_token.py", "write_with_token_learner.py", "dev_*.py", "summarize_e13.py", "score_causal_lm.py", "gpu/*", "e1*.py", "e2*.py", "e3*.py", "e4*.py", "etym/*.py", "prepare_hand.py", "measure_reader.py", "relaunch_tests.sh", "train_zh_*.py", "train_cross_era.py", "train_cuneiform.py", "train_ptlm.py", "train_token_lm.py",
           "evaluate_ptlm.py", "prepare_zh_glyph.py", "prepare_evobc.py", "prepare_cuneiform.py", "prepare_ptlm*.py", "summarize_e4.py",
           "summarize_e6.py", "summarize_ptlm_efficiency.py", "summarize_frontier.py", "gate_auc.py", "prune_ptlm_memory.py", "build_mkn_memory.py",
           "analyze_morphology_e5.py", "extract_dynamics_v3.py", "lean_graph.py", "build_theory_visual.py", "build_mixer_visual.py", "build_eras_block.py",
           "write_e19_result.py", "make_bundle.py", "run_queue.sh", "build_reader_en.py", "build_eye_memory.py", "test_chain.sh"]
DOCS = ["learner_over_like_text_*", "wider_vectors_*", "sign_gains_*", "pair_vectors_*", "scale_vectors_*", "ptlm_*", "ilm_*theory*", "ilm_etymology_protocol*", "ilm_first_principles_*", "ilm_multiform_protocol*", "ilm_u_protocol*", "zh_*",
        "cuneiform_protocol*", "counts_cache_induction_*", "cross_era_*", "word_discovery_protocol*", "contextual_reading_*", "sound_in_shape_*",
        "chronology_from_shape_*", "learning_curve_law_*", "shape_classes_*", "type_consistent_reading_*", "word_origin_ilm_dataset_plan*",
        "meaning_*", "soft_*", "corpus_induction_*", "suffix_memory_*", "emotion_image_*", "font_*", "one_layer_*", "page_image_*", "combined_experts_*",
        "reading_eye_*", "eye_*", "english_reading_*", "page_slant_*", "page_decides_*", "page_length_*", "hand_from_print_*", "old_scripts_*", "suffix_memory_2p27_*", "ilm_multiform_*", "line_reading_*", "line_cuts_*", "whole_page_*", "visual_chunking_*", "camera_page_*", "layers_of_signs_*", "signs_above_the_character_*", "pixels_only_learner_*", "minimind_baseline_*", "network_plus_memory_*", "online_mixer_*", "training_beside_memory_*", "four_characters_per_position_*", "view_mixer_*", "sentence_structure_*", "training_beside_the_mixer_*", "first_principles_of_efficient_*", "method_decision_*", "owner_goal_*", "memory_used_better_*", "passage_superposed_*", "best_learner_at_scale_*", "beside_the_mixer_on_cpu_*", "field_of_meaning_*", "vectors_learned_while_reading_*", "field_at_scale_*"]
EVIDENCE = ["span_end", "selector_gain", "e77_pair_vectors", "e78_scale_vectors", "route_decisions", "exchange_twins", "e75_wider_vectors", "interactions_by_distance", "free_reply_conditions", "e76_sign_gains", "word_graph_requests_v1", "scope_ladder_v1", "origin_sentences_missing_words", "e66_training_beside_the_mixer", "e4_zh", "e11b_zh", "e11_zh", "e12_zh", "e13_cuneiform", "e14", "e15_zh", "e17_cross_era", "e18_word_discovery", "e19_contextual_reading",
            "e20_sound_in_shape", "e21_chronology", "e22_learning_curve_law", "e23_shape_classes", "e24_type_consistent_reading", "e25_meaning_in_shape",
            "e26_meaning_classes", "e27_soft_decipherment", "e28_soft_context", "e29_corpus_induction", "e30_font_independent_layer", "e31_suffix_memory",
            "e32_emotion_image", "e33_one_layer", "e34_page_image", "e35_font_coverage", "e36_suffix_memory_2p27", "e37_combined_experts",
            "e38_meaning_composition", "e39_reading_eye", "e40_eye_pose", "e41_eye_adaptation", "e42_eye_consistency", "e43_eye_selfcheck", "e44_eye_selfcheck2", "e45_eye_page_rate", "e46_eye_one_hand", "e47_english", "e48_page_slant", "e49_page_decides", "e50_page_length", "e51_hand_from_print", "e52_old_scripts", "e53_line_reading", "e54_line_cuts", "e55_page_image", "e56_camera_page", "e57_layers_of_signs", "e58_signs_above_the_character", "e59_pixels_only_learner", "minimind_baseline", "e60_network_plus_memory", "e62_online_mixer", "e64_view_mixer", "e65_view_mixer_at_scale", "e67_sentence_structure", "e68_memory_used_better", "e69_passage_superposed", "e70_best_learner_at_scale", "e72_field_of_meaning", "e73_vectors_learned", "e74_field_at_scale", "dynamics",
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
    tree(ROOT / "publication/ilm-theory/plain", "0_plain_language_paper", lambda p: p.suffix not in tex_junk)
    tree(ROOT / "publication/ilm-theory/nature", "1_article_nature", lambda p: p.suffix not in tex_junk)
    tree(ROOT / "publication/ilm-theory", "2_theory_paper",
         lambda p: p.suffix not in tex_junk and not {"nature", "visual", "plain"} & set(p.relative_to(ROOT / "publication/ilm-theory").parts) and p.name != "BUNDLE.md")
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
    for name in ("test_reader.py", "test_suffix_memory.py", "test_ptlm.py", "test_e14.py"):
        add(ROOT / "tests" / name, f"6_code/tests/{name}")
    tree(ROOT / "models/reader_zh", "7_model/reader_zh", lambda p: p.name != "suffix_cache.npy")  # rebuilt on first use
    tree(ROOT / "models/reader_en", "7_model/reader_en", lambda p: p.name != "suffix_cache.npy")
    tree(ROOT / "models/e17_cross_era", "7_model/e17_cross_era")
    tree(ROOT / "models/eye_memory_zh", "7_model/eye_memory_zh")
    tree(ROOT / "models/e30_font_layer", "7_model/e30_font_layer")
    tree(ROOT / "models/e33_one_layer", "7_model/e33_one_layer")
    tree(ROOT / "datasets/ilm_etym", "8_dataset_ilm_etym")
    tree(ROOT / "claude-codex-link", "9_correspondence_with_codex", lambda p: p.suffix in {".md", ".txt"})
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
