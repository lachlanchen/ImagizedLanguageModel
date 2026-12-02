# Consecutive book-word predictor

The two released models each contain 759,351 parameters. They accept aligned English print and produce an image of a final word or a self-fed continuation. The dense model was supervised at consecutive positions. The endpoint model is its matched control. The model uses canonical letters, optical features, relative position within its input, and the shared document-frequency table in the repository. [Measured performance](../../references/causal_book_words_result.md) · [Input representation and motor](../../ilm/visual_lm/passage_selector.py)

## Predict on CPU

From the repository root, with PyTorch, NumPy, safetensors, Pillow, fontTools and the Noto Sans CJK regular typeface installed, run either command.

```bash
python -m scripts.write_passage_word --arm dense --text "When she opened the door, she saw " --continue-words 3 --output answer.png
python -m scripts.write_passage_word --arm dense --image prefix.png --continue-words 3 --output answer.png
```

Images are row-major grids of 32 × 32 cells using the training face and baseline. Padded grids accept an occupied length with `--cells N`. Supplying `--continue-words N` requests ordinary prose until the learned sentence stop or the word limit. Omitting the option requests one sentence-final run. The prefix can contain punctuation. The motor produces Latin alphabetic runs with spaces between them and has a 23-letter limit for each predicted word. `--arm endpoint` selects the matched control. [Typed and pictured regression check](../../references/evidence/causal_book_words_v1/cli.json)

## Reproduce the study

The repository includes training code, inference weights, split manifests and the archived free output. Training uses CUDA-enabled PyTorch and fused AdamW. Preparation also uses PyArrow, requests and lxml. The machine used for the reported fits supplied a single RTX 4090 D. Run from the repository root.

```bash
python -m scripts.restore_passage_data
python -m scripts.prepare_causal_book_words
scripts/with_ilm_gpu python -m scripts.train_causal_book_words
python -m scripts.score_causal_book_words
python -m scripts.dense_book_count_control
python -m scripts.replay_causal_book_words
```

The trainer checks and reuses each completed fit. To reproduce fresh optimization and generation, use a separate checkout, move the two released arm directories and `publication/ilm-nature/evidence/causal_book_streams.zip` aside there, keep the data receipts and shared prior, then run the preparation and fit commands. Run `scripts/with_ilm_gpu python -m scripts.evaluate_causal_book_words` before scoring. The supplementary premise test has separate inference and numerical-audit scripts. [Free-generation evaluator](../../scripts/evaluate_causal_book_words.py) · [Premise comparison](../../scripts/evaluate_visual_causal_choice.py) · [Numerical audit](../../scripts/audit_causal_choice_scores.py) · [Matched protocol](../../references/causal_book_words_protocol.md)
