# The owner's goal and chain of thinking

This file records what the owner of this project has asked for, in the order the thoughts were given, and where the work stands against each. It is kept so that the direction is not lost between sessions. The owner speaks by voice; where the transcription misheard a word, the word meant is given (the owner corrected these in the same messages).

Last updated 1 December 2026.

## The goal, in one paragraph

Find a way for a machine to learn and digest language directly from visual material, far more efficiently than today's large language models (ten, a hundred, possibly a thousand times), so that a language model can be trained on a small machine. Language is treated as image: not only the glyph, but the meaning, the semantics, the feeling of a text are a kind of image. The way is to be found from solid mathematics, with ideas from physics, chemistry, biology and neuromorphic learning, and proved in Lean. It does not have to be one particular design; what matters is that it is more efficient and that it is real.

## The chain of thinking, as given

1. **Language is an image.** "In my design, language is an image. Not just the glyph itself is the image, but the whole meaning, semantics, everything, emotion, everything are a kind of image." (Transcribed as "knife"; the owner spelled out GLYPH.)
2. **The input may be a string of glyphs or whole pages.** "As my original thought, it might treat the text as a string of glyphs. It's one way to think, but you can also directly feed in the pages of the book. It doesn't have to be any way, as long as it's more efficient."
3. **Meaning is a superposition, and the word has several right readings.** Evidence that adds up while predicting is one. Layers read at once is another: "When we read a page of a book, its semantics, grammar, meaning, emotions are superimposed, not token by token. Like a fast reader, they read the meaning layer by layer." Glyphs clumped into merged ink is a third. "It can be explained in multiple ways. It's okay either way." The point of all of them: "a fast meaning digestion with visual."
4. **Efficiency is the measure.** "Maybe 10 times, 100 times, or 1,000 times more efficient way to learn and digest languages from the visual material directly. So we can train our language model on more small computation devices."
5. **Solid mathematics first.** "From the mathematics, physics, chemistry, biology, neuromorphic learning, find the way, the true math, a new paradigm." With Lean. (Transcribed as "Sonnet math"; the owner spelled out SOLID.) "Think out of the box."
6. **Writing as a side effect.** Because the model works with glyphs, it can output glyphs, and so write in other forms of a script, including historical ones: "like Chinese, it can output the oracle, seal and other forms." (Transcribed as "sayre"; the owner spelled out SEAL.)
7. **Any language, including dead ones.** "It can eat any other languages, maybe historic languages that already disappeared, like Khitan," and Tangut (the owner named Xixia and Dangxiang). No multilingual support is assumed: "aiming to learn the languages on this planet, directly analyse its structure and learn it."
8. **Discovery from the text itself. The owner called this the best part.** "You can discover the language's meaning structure directly by feeding thousands of texts. There's no need to give the textbook and also the grammar book. No need at all. You just directly discover structure from the text itself. You can find the meaning of these words, the grammars, and everything."
9. **Not only alphabets.** "Not just alphabet and also characters like Chinese."
10. **Document it.** "Document all these things into our references in this GitHub repo, so we not only find the discovery, but also record what we asked you to find: our goal, my chain of thinking."

## Standing instructions from earlier sessions

* No toys: a real model, a real dataset, real tests. No excuses.
* A reading ability like a person's: people do not train on every font and size. Font independence matters but should be a light, clever part, not most of the model.
* Papers at two levels: Nature-journal standard, and one a lay person can follow and be convinced by. Regular TeX, PDF and Lean output, one zip bundle.
* Push to GitHub without asking. No confirmations.
* Keep failures. Register a test before running it.
* A course correction on 1 December 2026: do not sink into small things (the reading of photographed pages was the example); keep the main goal in front.

## Where the work stands against each point

| Point | State | Where |
|---|---|---|
| 1. Language as image, meaning as image | Each sign has a meaning image counted from text; a page's image is the sum of its signs' images. Worth 0.117 bits per character in Chinese, 0.009 on English words, 0.003 on English letters. | E34 `page_image_result.md`, E57 `layers_of_signs_result.md` |
| 2. Glyph strings or whole pages | Both are read: cells, uncut lines, whole page images at any size, pages turned, blurred and grainy by a program. No real photograph yet. | E49 to E56 |
| 3. Superposition | Proved: images superpose in any order, layers add in the exponent, a superposition can be read back, a reading of the gist survives skipped and misread words. A one-pass gist reader exists in development. | `Layers.lean`, `Gist.lean`, `ilm/gist.py` |
| 4. Efficiency | The count system learns with no gradient step. Chinese: 5.86 bits per character in 77 CPU-seconds; a small transformer trained here had reached 6.21 after 65,483 seconds and was still behind. English: two layers built and scored in minutes, 1.779 bits per character. **Not shown:** any comparison with a large language model, or equal quality with one. A count model has a quality ceiling well below theirs. | E14, E15, E22, E57 |
| 5. Solid mathematics | 264 results in Lean 4 with Mathlib, none with an unproved step, 225 audited to the three standard axioms. | `formal/ilm_theory` |
| 6. Writing glyphs, historical forms | The tool writes its continuation as a page image in its own print. Historical forms are read (seal script and others from modern print, 62% to 84%, bars missed) but not yet written. | `ilm.reader write`, E52 |
| 7. Any language, dead ones | Chinese, English, Sumerian cuneiform and Egyptian hieroglyphs are in the dataset and in tests. Khitan and Tangut: nothing yet; no corpus is in the repository. | `datasets/ilm_etym` |
| 8. Discovery from the text itself | An alphabet and words from page images with no character codes (English). Words above the character by counting (Chinese). **Not yet:** grammar and meaning discovered and checked against what scholars know, in a language the model was told nothing about. This is the next test. | E59, E58 |
| 9. Chinese as much as alphabets | The character layer carries meaning (E58); in cells, a learner without codes has 9,301 pictures for 9,851 characters. Chinese lines without cells are not read yet. | E58, E59 |
| 10. Documentation | This file; a result document per test; `AGENTS.md` for the working state. | `references/` |

## What has not been shown, plainly

* That the model understands. It predicts, reads and groups; nothing more is claimed.
* That it is a thousand times more efficient than a large language model at what a large language model does. The measured multipliers are against small networks trained on the same data here, at the count model's level of quality.
* Reading of real photographs, of Chinese lines without cells, of Khitan or Tangut.
* Writing in historical forms.

## Next, in order

1. Structure discovered from the text itself in a dead language: given Egyptian hieroglyphic sentences as bare rows of signs, find the words, the classes of words and which different spellings are one word, and score each against the Egyptologists' annotation.
2. Writing in a chosen historical form of Chinese from the stored images of each stage.
3. A measured efficiency comparison at equal quality against a network trained by gradient descent on the same task, on this machine.
4. Khitan and Tangut, if text can be obtained under a licence that allows it.
