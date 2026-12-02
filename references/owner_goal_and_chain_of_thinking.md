# The owner's goal and chain of thinking

This file records what the owner of this project has asked for, in the order the thoughts were given, and where the work stands against each. It is kept so that the direction is not lost between sessions. The owner speaks by voice; where the transcription misheard a word, the word meant is given (the owner corrected these in the same messages).

Last updated 2 December 2026.

The reference shelf now covers all eleven supplied paths, representing nine distinct books. The first reader trained with that shelf selects written lexical parts. On 71 cropped Jin headwords it wrote 60 attested final segments after optical training on other words. The next question is whether it can read the evidence in an entry and explain an origin that its headword alone cannot determine. [Books, trained weights, successes and errors](dictionary_parts_result.md)

A causal reader now uses the prepared book prose for next-glyph learning. It scored 2.504 bits against 3.848 for adjacent-glyph counts and can return two different visible answers to familiar requests about one entry. The reserved rewordings produced zero complete pairs, and further paraphrase training failed its transfer rule. The engineering goal now calls for an independent test of request interpretation. [Model, failures and samples](dictionary_stream_result.md)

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
| 4. Efficiency | **The view mixer (E64): one pass, no gradient through anything, each unit learning from its own error.** English 1.529 bits per character in 92 CPU-seconds (count system 1.769, a standard compressor 1.567); Chinese Wikipedia 5.316 (5.405; 5.626); MiniMind's text 3.808 (4.508; 4.055). Still 1.47 behind MiniMind on MiniMind's text. Before it: the count system learns with no gradient step. Chinese: 5.86 bits per character in 77 CPU-seconds; a small transformer trained here had reached 6.21 after 65,483 seconds and was still behind. English: two layers built and scored in minutes, 1.779 bits per character. **Not shown:** any comparison with a large language model, or equal quality with one. A count model has a quality ceiling well below theirs. | E14, E15, E22, E57 |
| 5. Solid mathematics | 307 results in Lean 4 with Mathlib, none with an unproved step, 268 audited to the three standard axioms. | `formal/ilm_theory` |
| 6. Writing glyphs, historical forms | The tool writes its continuation as a page image in its own print. Historical forms are read (seal script and others from modern print, 62% to 84%, bars missed) but not yet written. | `ilm.reader write`, E52 |
| 7. Any language, dead ones | Chinese, English, Sumerian cuneiform and Egyptian hieroglyphs are in the dataset and in tests. Khitan and Tangut: nothing yet; no corpus is in the repository. | `datasets/ilm_etym` |
| 8. Discovery from the text itself | An alphabet and words from page images with no character codes (English). Words above the character by counting (Chinese). **Not yet:** grammar and meaning discovered and checked against what scholars know, in a language the model was told nothing about. This is the next test. | E59, E58 |
| 9. Chinese as much as alphabets | The character layer carries meaning (E58); in cells, a learner without codes has 9,301 pictures for 9,851 characters. Chinese lines without cells are not read yet. | E58, E59 |
| 10. Documentation | This file; a result document per test; `AGENTS.md` for the working state. | `references/` |

## A clarification from the owner (1 December 2026, later)

"You can work on any other language, it's okay. But you can still focus on Chinese and English, so it can understand Chinese and English, and we can verify it. The main goal is you first try to find the more efficient model, the more efficient mathematics, that can learn language more efficiently than the current state-of-the-art large language model: the new algorithm, new model architecture, new mathematics. For this extinct language, it's okay, you can work on it, but it's not our main goal. It can be a support of our model. Our main goal is to truly find the model that is more efficient than the current state-of-the-art large language model, the next-generation large language model." The gist reader likewise: "I don't mean you have to switch to a gist reader. You can, but it doesn't have to."

So the order of work is: (1) the model and its mathematics, for efficiency of learning, verified in Chinese and English; (2) everything else as support.

## References and the baseline named by the owner (1 December 2026, later still)

"Before, I gave some references like Pixel GPT and also DeepSeek-OCR and also maybe MiniMind, which is a traditional transformer-based GPT model that can be trained easily on a small device. These are references. If they can give you insight, it's okay. You can use MiniMind as your baseline. Our model should learn faster and more deeply, more directly, more efficiently than a traditional large language model. I think visual learning is more efficient, more intuitive, more first-principle. Find the model, the math, the algorithm, the architecture from first principles. The computation is not a very big problem. The most important thing is that we can train and get this very good image language model directly, maybe on a simple 4090 or 5090, or on CPU, whatever. The point is that it may bring the large language model to more common people."

* **Pixel GPT** and **DeepSeek-OCR**: references for learning language from rendered text and for a page image as a compact form of its text.
* **MiniMind** (github.com/jingyaogong/minimind, Apache-2.0), as read from its README on 1 December 2026: a conventional GPT with a 6,400-token BPE vocabulary; sizes 26M parameters (8 layers, width 512) and 64M (8 layers, width 768); pretraining text `pretrain_t2t_mini.jsonl`, 1.2 GB, mostly Chinese; about 1.2 hours of pretraining and 2.3 hours for pretraining plus fine-tuning on one RTX 3090. Its README reports no loss or perplexity as numbers; on C-Eval the 64M model scores 24.9%, which is chance for four choices.
* **The comparison that follows from this:** the same training text, the same held-out text, one measure (bits per character), and the computation each learner used. This machine has four CPU cores and no GPU, so MiniMind cannot be trained here at its size; its released model can be scored here, and the scripts for our side run anywhere.

## Later instructions the same day

* "You don't have to use the superposition. You just need to find the most efficient algorithm and model. You first find the method, math and model, then work on it."
* "You focus on the problem from the first principle."

In answer: [`first_principles_of_efficient_language_learning.md`](first_principles_of_efficient_language_learning.md) reasons the problem from the ground up and governs what follows. Its core: facts belong to a memory written once; structure needs a notion of which contexts are alike; whether that notion can be learned by local one-pass updates is the one open question.

## Development outcomes kept for the record (not registered tests)

* **Structure from Egyptian sign rows alone** (`ilm/discover.py`, `scripts/dev_discover_egyptian.py`; 94,704 words, 302,214 signs; scored on the development sentences): word boundaries from how badly neighbouring signs foretell each other, F1 0.50 to 0.53 where 31% of places are boundaries; twelve classes of words from the company they keep, purity 42.5% against 28.0% for the most frequent part of speech; finding another spelling of the same word among 1,844 words, mean reciprocal rank 0.043 by company (chance 0.004) and 0.328 by shared signs. Weak on a corpus this small. Parked as support work.
* **A route through classes of words** (`scripts/dev_similar_contexts.py`; validation text): 256 classes found from the company words keep, the count system over the stream of classes, joined as a third route: 1.7459 to 1.7414 bits per character. Counting over hard classes is not what the learner lacks.
* **One-pass gist reader** (`ilm/gist.py`, `scripts/dev_gist.py`; 4,000 training tweets): emotion read from the passage image at 62.4% against 64.0% from the text (majority 34.9%), 57.0% in an unfamiliar typeface with no adaptation, word order 84.6% against 85.4%. Parked; its theorems are in `Gist.lean`.

## What has not been shown, plainly

* That the model understands. It predicts, reads and groups; nothing more is claimed.
* That it is a thousand times more efficient than a large language model at what a large language model does. The measured multipliers are against small networks trained on the same data here, at the count model's level of quality.
* Reading of real photographs, of Chinese lines without cells, of Khitan or Tangut.
* Writing in historical forms.

## Later the same day: the view mixer, and two corrections

* Built and tested (E64, [result](view_mixer_result.md)): many counted views of the context, mixed by units that learn while they read. It is the best cheap learner the project has. It does not reach MiniMind.
* **The visual part, measured inside it:** a code for the characters built only from the pictures of their glyphs reads Chinese Wikipedia 0.027 bits per character better than a code by frequency, 78% of what a code by the company characters keep gives.
* **Where MiniMind is ahead:** its lead grows with every character of a passage. That is what a network is still needed for.
* **Two mistakes of mine, caught and corrected in the result:** unknown characters had not been charged for; and my first way of joining the learner to MiniMind was not a valid model and overstated the gain (0.161 where the valid join gives 0.057).
* **Structure found from the text itself (E67), the point the owner called the best part:** told nothing about punctuation, the learner finds which signs structure a sentence (the full stop, the comma, the line end, words that open a new point) and reads better for keeping track of them. It finds most of what hand-made punctuation rules give in two of three tests.
* Running: E65, the same learner over all 488 million characters of MiniMind's pretraining text.

## Evening of 1 December 2026: what the gap to MiniMind is made of

* **E11b finished** ([result](zh_long_transformer_result.md)): a two-million-parameter transformer given ten scheduled passes over Chinese Wikipedia (121,392 CPU-seconds) still does not reach the count memory built in 14. By the protocol: more than 950 times less computation; in CPU-seconds more than 8,765.
* **E65 finished** ([result](view_mixer_at_scale_result.md)): the learner over all 488 million characters of MiniMind's text, one pass, 4.3 CPU-hours on one core. It reads the held-back slice at 3.162 bits per character (3.808 after 2% of the text); MiniMind at 2.335. Joined with MiniMind it lowers the network's loss by 0.146 bits per character (0.057 before): at the network's own scale the counting learner holds more that the network lacks. More text stopped paying at this table size; 4 of 5 predictions held.
* **E65's token learner has read all 298.7 million tokens** of MiniMind's text before the slice, in 3.2 CPU-hours. It reads the slice at 3.10 bits per character; MiniMind at 2.33. Taken apart ([first principles, 7f](first_principles_of_efficient_language_learning.md)):
  * **Locally the counting learner is as good as the network.** MiniMind given only the last eight tokens is a bit per token worse than the learner, and level with it given sixteen. Its whole lead is made by what stands sixteen to a few hundred tokens back.
  * **Part of it is memory used badly.** Exact counts of all the text, laid over the learner, gain 0.18 bits per character, almost all from contexts of two to four tokens: the learner's tables overflow at this scale. Keeping a context that has met one follower in one cell (compact cells; proved to keep the same counts in `IlmTheory.Compact`) and giving the short contexts more of the same memory gain 0.2 to 0.25 bits per token in development. Registered as [E68](memory_used_better_protocol.md), running.
  * **The rest is the meaning of the passage.** Half of what long context gives MiniMind is on tokens new to the passage. This is the owner's picture made into a counted view: every content sign of the passage says, by its own counts, what tends to follow in passages where it stands, and what they say is superposed in the exponent (`bag=` in the library; `IlmTheory.Passage` proves that for independent signs this is exact, in any order and for any number of signs). In development it lowers the loss by a steady 0.14 bits per token, and with the memory used better by 0.39.
* **E68, the same memory used better, registered** ([result](memory_used_better_result.md)): half the memory now does what all of it did; with all of it the learner is 0.100 bits per token better and a quarter faster. Two thirds of what development promised; 2 of 5 predictions held.
* **E69, the passage superposed, registered** ([result](passage_superposed_result.md)): it helps steadily, −0.054 bits per token, −0.025 per character, −0.184 with the memory used better; but two to three times less than the development runs early in the text had shown, so 3 of 5 predictions failed and by its rule it is not adopted. The lesson is about method: develop at the scale of the test.
* **E70, all of it together over MiniMind's whole text** ([result](best_learner_at_scale_result.md)): the memory used better, the passage superposed and views of the passage's opening, one pass over all 298.8 million tokens in 3.5 CPU-hours and 7.3 GB. The slice at 2.989 bits per character (3.104 before, MiniMind 2.335): the first counting learner under three. Joined with MiniMind it lowers the network's loss by 0.167 bits per character (0.146 before). The counted gains add but are small; 2 of 5 predictions held. What is left is generalisation over the passage, not memory.
* **The field of meaning images ([E72](field_of_meaning_result.md), registered, 3 of 4 predictions held):** generalisation needs something continuous, not counted. Every sign adds its vector to a field decaying at four time scales (leaky integrators, `IlmTheory.Field`); at each question of the code learned linear units read it, one shared and one for each of about 120 kinds of last sign. Measured on tokens 2²⁵ to 2²⁶: −0.139 bits per token against the plain learner, −0.110 on top of the passage superposed, and growing through the stream. The first registered device of this line that generalises; it kept three quarters of its development gain at the larger scale, where counted views kept a third to a half. It joins the next pass over all of MiniMind's text.
* **The signs' vectors learned while reading ([E73](vectors_learned_while_reading_result.md), all four predictions held):** the field's vectors were fixed (company); now, after each sign, the vectors of the last 16 signs take one step along what the readouts wanted of the field, each by its share in it (`IlmTheory.Field.field_moves_with_one_vector` proves the step is the gradient). Registered: −0.167 bits per token against fixed vectors (0.06 predicted); the learned field is 0.306 below the plain learner; 8% more time. It kept 89% of its development gain at the larger scale. Still one pass, still learning while it reads: a small recurrent model trained one step a token, beside counts that keep the facts. Wider vectors ([E75](wider_vectors_result.md), all three predictions held) add 0.040: the wide learned field is 0.347 bits per token below the plain learner. Next: the learned field over all of MiniMind's text ([E74](field_at_scale_protocol.md), registered and running), where the gap to the network is measured.
* **The glyph's picture as the meaning image (development, 2 December, morning):** on MiniMind's characters the learned field lowers the loss from 4.300 to 3.988 bits per character. Started from each character's picture instead of its company it is worse (4.033); picture and company side by side are exactly as good as company alone at the same width (3.967 both). So, for what comes next in common text, the meaning image of a character is learned from its company, and its glyph does not add to it once learning has run; the glyph's own value is where company is missing (characters never or rarely seen, E4 and E13). The owner's picture holds in this form: the meaning of a context is a superposition of images of its signs, and those images are learned, not drawn.
* **Cost per token, counted** ([evidence](evidence/minimind_baseline/operations_per_token.json)): the view mixer does about 9,000 operations a token, learning included; training a network of MiniMind's size does about 168 million, 18,600 times more. At unequal quality: the 1,000-fold saving the owner asks for has to be shown at equal quality, which is what E66 (graphics card) and E71 (this machine's size) test.
* **A network beside the learner** (proved, `IlmTheory.Beside`): trained on the loss of the join, the network's gradient on a token is weighted by its responsibility for it, which falls as the learner's probability rises; a token the learner already predicts asks little of the network.
* Tried and not helping: contexts kept by the classes of their signs (+0.018), memories of the single follower of long contexts (+0.018 at full scale), longer contexts (+0.003).

## Next, in order (revised 2 December 2026, early morning)

1. **On a GPU (the owner's 4090, or a session that has one):** a network of MiniMind's shape trained beside the cheap learner against the same network trained alone, same text, bits per character against seconds (E61/E66). This is the test that bears most directly on the goal.
2. **On this machine:** E72 and E73 (running): the field of meaning images, with fixed and with learned vectors, at 2²⁶ tokens. If they hold, the field with learned vectors joins E70's settings for a pass over all of MiniMind's text, which is where the gap to the network is measured. Then E71: a small network trained beside the learner on this machine's CPU.
3. **Support, parked:** writing in historical forms of Chinese; structure from the texts of dead languages; the one-pass gist reader; Khitan and Tangut if text can be had under a licence that allows it.
