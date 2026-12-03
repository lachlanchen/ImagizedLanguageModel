# Pictured sentence editor

The editor uses a pictured title, headings, surrounding paragraph and selected English sentence. It keeps the selected sentence or replaces a contiguous group of word images. A learned logistic ranker chooses among edits induced from 224 training pages and fitted on a further 63 pages. All 287 examples passed individual model-based review for support and readability. The only operations used by the released checkpoint paint words from the current page or delete them. Inference accepts new word images through the same grid interface. The output ends mechanically when the edit finishes. [Training bank](../../references/verified_decontext_training_result.md) · [Registered design](../../references/pictured_standalone_reviewed_fit_protocol.md)

On 256 development pages the editor matched at least one feasible human wording on 89, compared with 88 for copying the input sentence. On the 166 items where every feasible reference required a change, it matched one. The supplied title in that case was *Teen Titans Go! To the Movies*. The writer replaced the opening pronoun with the title and preserved the release statement. The model emitted a different sentence on four pages. This checkpoint is a research editor for aligned typeset inputs. [Full score](../../references/evidence/standalone_reviewed_sentence/score.json) · [Original input](examples/input.png) · [Original emission](examples/output.png)

Run from the repository root with the project dependencies installed.

```sh
python3 -m ilm.visual_lm.standalone_page \
  --page models/standalone_reviewed_sentence/examples/input.png \
  --output /tmp/ilm-answer.png
```

To render another paragraph, supply the entire article paragraph and the exact sentence to revise. The renderer places the article title, section heading, preceding text, selected sentence and following text into five 32-pixel-grid bands. For repeated sentences select a specific occurrence with zero-based Unicode character offsets and an exclusive end.

```sh
python3 -m scripts.prepare_standalone_page \
  --title "Article title" --paragraph paragraph.txt \
  --sentence "Exact sentence from the paragraph." --output /tmp/ilm-input.png
python3 -m ilm.visual_lm.standalone_page --page /tmp/ilm-input.png --output /tmp/ilm-answer.png
```

The example derives from Wikipedia contributors’ article revision and the human Decontextualization dataset of Choi et al. The raw example input, selected sentence and model output are provided under CC BY-SA 3.0. The model's exact match was the first gain in the frozen release order. [Original article revision](https://en.wikipedia.org/w/index.php?title=Teen_Titans_Go!_To_the_Movies&oldid=857105470) · [Dataset and licence](https://github.com/google-research/language/tree/master/language/decontext) · [Original target and controls](../../references/evidence/standalone_reviewed_sentence/specimens.zip)
