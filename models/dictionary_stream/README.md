# Read a pictured dictionary entry or continue a glyph stream

The same 381,682-parameter network accepts a strip of glyph images in both modes. Given a pictured question and entry, it copies a variable-length answer from the visible source. Given only a prefix, it predicts the next glyph image, appends it, and repeats. The released interface runs locally on CPU with PyTorch. [Experiments and known failures](../../references/dictionary_stream_result.md)

The supplied English example asks for the ancestor of *-ambulist* and the gloss assigned to it. The released reader writes **ambulō** for the first question and **to walk** for the second. The Chinese example asks for the opening definition and the sound component of 禛. The corresponding answers are **以眞受福** and **眞**. The supplied pages, questions and answer PNGs use the actual model interface.

```bash
python -m scripts.write_dictionary_stream \
  --page-png models/dictionary_stream/examples/en-entry.png \
  --question-png models/dictionary_stream/examples/en-question-2.png \
  --output answer.png

python -m scripts.write_dictionary_stream \
  --page 'The word comes from ' --continue-glyphs 16 --output continuation.png
```

For another entry use either a black-on-white PNG strip or typed text with `--page` and `--question`. Each pictured cell is 32 by 32 pixels. Both strips in question mode accept 1–160 cells. The optical model receives measured pixels and cell boundaries. Typeset examples use Noto CJK. Unsegmented page photographs fall outside this checkpoint's interface. Prompt wording matters. Use “What was the source word?” or “What did the source word mean?” for English dictionary entries and “此字本義為何？” or “哪個字作聲符？” for Shuowen entries.

`reader.safetensors` is the released primary model. `--arm repeated` and `--arm varied` load the matched follow-up checkpoints. Additional question formulations failed the registered transfer test. All three share the original causal predictor. Free continuation chooses from 512 training classes (511 distinct bitmaps). The output length is supplied by the caller. The extractive answer mode can copy visible glyphs beyond that inventory. It cannot supply an explanation absent from the entry.

### Train in a separate directory

The corpus builder uses the open English and Chinese records in the repository and the four keyed private book transcriptions on the prepared workstation. The earlier eye has already been trained with the larger nine-book shelf. The isolated run directory holds private text and resumable states. Public result receipts contain aggregates. The original books are required to reproduce pretraining from scratch. Published model inference requires only the checkpoint and image inventory. [Shelf preparation](../../datasets/ilm_etym/pictured_parts/README.md)

```bash
export ILM_DICTIONARY_RUN_DIR="$PWD/artifacts/my-dictionary-training"
python -m scripts.etym.dictionary_stream
scripts/with_ilm_gpu python -m scripts.train_dictionary_stream
python -m scripts.evaluate_dictionary_stream
scripts/with_ilm_gpu python -m scripts.adapt_dictionary_questions
python -m scripts.replay_dictionary_stream
```

The final checkpoint of each fit is kept, and a completed fit refuses to overwrite its results. The four public example pairs above can be replayed without the private corpus or CUDA. Public English examples derive from Wiktionary contributors via Wiktextract and Kaikki under CC BY-SA 4.0. Chinese examples follow shuowen.org's Apache-2.0 transcription of the classical text. [Source register](../../datasets/ilm_etym/sources.json)
