# Learning which words to replace on a pictured page

This checkpoint revises a highlighted English sentence using the title and paragraph printed around it. On 159 fresh development pages where all feasible human answers changed the sentence, it matched a complete human answer on ten. An earlier learned editor matched one, and exchanging the surrounding pages between articles gave zero. Across all 256 pages the new editor scored 82 exact answers, below the earlier editor's 96 and the 95 obtained by copying the sentence. [Case-level comparisons](../../references/evidence/context_span_writer/score.json)

### Run on the original images

From the repository root, load the released weights and write a PNG on CPU.

```sh
python3 -m scripts.write_context_span_writer \
  --page models/context_span_writer/examples/gain/source.png \
  --output /tmp/ilm-span-answer.png
cmp /tmp/ilm-span-answer.png models/context_span_writer/examples/gain/trained.png
```

The first gain in release order expands “Aalto” to “Saara Aalto” and preserves the rest of the sentence. With a different article as context, the same weights inserted “Normandy landings”. The first loss replaces the generic plural “Detectors” with “Particle detector”. One annotator accepted the unchanged sentence, and four supplied other revisions. Both the gain and the loss reproduce byte for byte with the command above and the corresponding source image. The original illustrations derive from Wikipedia contributors’ revisions and Choi et al.’s Decontextualization dataset, under CC BY-SA 3.0. [Gain output](examples/gain/trained.png) · [Loss output](examples/loss/trained.png) · [All example controls](../../references/evidence/context_span_writer/specimens.zip) · [Saara Aalto revision](https://en.wikipedia.org/w/index.php?title=Saara_Aalto&oldid=846611261) · [Particle detector revision](https://en.wikipedia.org/w/index.php?title=Particle_detector&oldid=830570306) · [Dataset](https://github.com/google-research/language/tree/master/language/decontext)

To use a different paragraph, place it in a UTF-8 file and supply the exact sentence to revise. The renderer arranges the title, section, earlier text, selected sentence and later text in five aligned bands of glyph images. The writer accepts this image format. It ends the answer after painting the selected edit.

```sh
python3 -m scripts.prepare_standalone_page --title "Article title" \
  --paragraph paragraph.txt --sentence "Exact sentence from the paragraph." \
  --output /tmp/ilm-span-page.png
python3 -m scripts.write_context_span_writer \
  --page /tmp/ilm-span-page.png --output /tmp/ilm-span-answer.png
```

### What the checkpoint learned

The network estimates where to remove a span and which contiguous span of the source page to insert. It can also keep the original. Training sums the probability of every pair of addresses that paints the same answer. The output consists of original word pixels, so sharp glyphs are a property of the copying operation. Choosing the correct words and context is the learned task. The one-edit constraint made all human wordings unreachable on 86 of 159 pages requiring change. On 33 further pages the writer missed a reachable wording when proposing candidates, and on 30 it proposed one but selected another answer. A complete probability recount found that all 37 reachable human wordings omitted on those 33 pages scored below the emitted answers. Adding them to the candidate list would preserve the same preference. Exact agreement can miss a valid paraphrase. [Frozen probability recount](../../references/context_span_reference_probability_result.md) [Registered model and evaluation](../../references/visual_context_span_writer_protocol.md)

The checkpoint contains 10,173 trained parameters and 33,408 fixed optical coefficients transferred from a visual writer trained on one million revision families. Of 287 individually reviewed training examples, 277 had a target reachable by this operation. Twelve passes gave 3,324 optimizer steps. Preparing and fitting this head took 15.48 seconds on one CPU core. The timing excludes the earlier optical training, dataset preparation and evaluation. The 179,276-byte checkpoint includes the optical coefficients required at inference. [Training receipt](fit.json) · [Optical parent](../discofuse_visual_twins/README.md) · [Training selection and limitations](../../references/verified_decontext_training_result.md)
