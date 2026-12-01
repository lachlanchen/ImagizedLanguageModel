# E67: where a sentence stands, found by the learner and counted on (result)

Protocol: [sentence_structure_protocol.md](sentence_structure_protocol.md), registered before the test code. Evidence: [`evidence/e67_sentence_structure/result.json`](evidence/e67_sentence_structure/result.json) (frozen), per-block sums in `blocks.npz`. Code: [`ilm/structure.py`](../ilm/structure.py), [`scripts/e67_sentence_structure.py`](../scripts/e67_sentence_structure.py). Run 1 December 2026.

**5 of 7 registered predictions held. By the registered rule (predictions 1 to 4) the state of a sentence can be found by the learner and counted on: not established. The marks help in every case and what the learner finds is punctuation, but with characters as signs on MiniMind's text the gain is smaller than registered and less than 60% of what marks given by hand give.**

## What was run

Three learners, each as in E64 but with tables a quarter the size, each reading its training text once and then its test text. Bits per character on the test text:

| Learner | No marks | Marks found by the learner | Marks given by hand | Found minus none | Given minus none | Found as a share of given |
|---|---:|---:|---:|---:|---:|---:|
| Characters, Chinese Wikipedia | 5.458 | **5.375** | 5.342 | -0.083 [-0.086, -0.079] | -0.115 [-0.120, -0.111] | 72% |
| Characters, MiniMind's text | 3.879 | **3.853** | 3.820 | -0.026 [-0.028, -0.025] | -0.059 [-0.062, -0.056] | 45% |
| MiniMind's tokens, MiniMind's text | 3.961 | **3.901** | 3.877 | -0.060 [-0.062, -0.057] | -0.084 [-0.087, -0.081] | 71% |

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Chinese Wikipedia, characters: found at least 0.05 below none | -0.083 [-0.086, -0.079]: held |
| 2 | MiniMind's text, characters: at least 0.04 below | -0.026 [-0.028, -0.025]: **failed** |
| 3 | MiniMind's text, tokens: at least 0.05 below | -0.060 [-0.062, -0.057]: held |
| 4 | Found gives at least 60% of what given gives, in each | 72%, 45%, 71%: **failed** |
| 5 | In each, a "since" class kept holds the full stop or the comma | yes, yes, yes: held |
| 6 | Joined with MiniMind, the token learner with marks found reads the slice better than without | -0.004 [-0.005, -0.004]: held |
| 7 | Finding under 10 CPU-minutes, every pass under 15 | finding 216 s, 218 s, 229 s; longest pass 516 s: held |

## What the learner found

It was told nothing about any script. Each class is a branch of its own code by company; the score is the bits saved in foreseeing the kind of the next sign, by counting on a million signs of the training text.

**Characters, Chinese Wikipedia** (443 candidate classes):

| Mark | Signs in the class | Share of the text | Bits saved | Most frequent members |
|---|---:|---:|---:|---|
| signs since the last | 202 | 12.4% | 0.063 | `，` `。` `、` `和` `為` `不` `了` `之` |
| signs since the last | 3 | 1.3% | 0.061 | `e` `a` `o` |
| signs since the last | 12 | 1.6% | 0.060 | `n` `r` `s` `l` `m` `f` `w` `x` |
| signs since the last | 87 | 3.1% | 0.057 | `n` `r` `t` `s` `l` `h` `c` `d` |
| signs since the last | 1 | 1.8% | 0.053 | ` ` |
| signs since the last | 276 | 12.6% | 0.047 | `的` `中` `人` `国` `國` `成` `上` `其` |
| the sign after the last | 1 | 2.4% | 0.044 | `\n` |
| the sign after the last | 87 | 3.1% | 0.043 | `n` `r` `t` `s` `l` `h` `c` `d` |
| the sign after the last | 368 | 3.1% | 0.040 | `e` `i` `a` `o` `u` `y` `战` `過` |
| the sign after the last | 1 | 1.8% | 0.038 | ` ` |
| the sign after the last | 2 | 1.6% | 0.037 | `0` `2` |
| the sign after the last | 371 | 3.1% | 0.036 | `行` `部` `斯` `使` `工` `S` `口` `P` |

**Characters, MiniMind's text** (436 candidates):

| Mark | Signs in the class | Share of the text | Bits saved | Most frequent members |
|---|---:|---:|---:|---|
| signs since the last | 27 | 3.1% | 0.082 | `n` `t` `r` `s` `m` `c` `p` `y` |
| signs since the last | 4 | 1.5% | 0.077 | `a` `o` `i` `ú` |
| signs since the last | 69 | 3.1% | 0.075 | `e` `a` `o` `i` `l` `u` `A` `短` |
| signs since the last | 1 | 2.3% | 0.074 | ` ` |
| signs since the last | 78 | 3.1% | 0.072 | ` ` `-` `)` `(` `|` `/` `'` `读` |
| signs since the last | 113 | 12.6% | 0.069 | `，` `。` `是` `：` `了` `下` `于` `地` |
| the sign after the last | 374 | 3.0% | 0.047 | `h` `作` `d` `品` `意` `者` `《` `结` |
| the sign after the last | 403 | 3.1% | 0.047 | `他` `进` `力` `合` `电` `工` `公` `回` |
| the sign after the last | 69 | 3.1% | 0.042 | `e` `a` `o` `i` `l` `u` `A` `短` |
| the sign after the last | 27 | 3.1% | 0.041 | `n` `t` `r` `s` `m` `c` `p` `y` |
| the sign after the last | 78 | 3.1% | 0.039 | ` ` `-` `)` `(` `|` `/` `'` `读` |
| the sign after the last | 417 | 6.3% | 0.037 | ` ` `成` `物` `最` `-` `提` `么` `明` |

**MiniMind's tokens** (457 candidates):

| Mark | Signs in the class | Share of the text | Bits saved | Most frequent members |
|---|---:|---:|---:|---|
| signs since the last | 1 | 3.2% | 0.027 | `。` |
| signs since the last | 1 | 4.6% | 0.018 | `，` |
| signs since the last | 243 | 12.5% | 0.018 | `，` `。` `：` `一` `为` `小` `以` `（` |
| signs since the last | 1 | 1.0% | 0.011 | `\n` |
| signs since the last | 1 | 0.6% | 0.011 | `.` |
| signs since the last | 31 | 1.5% | 0.009 | `\n` `如果` `技术` `其中` `比如` ` 3` `首先` ` 5` |
| the sign after the last | 1 | 3.2% | 0.011 | `。` |
| the sign after the last | 243 | 12.5% | 0.007 | `，` `。` `：` `一` `为` `小` `以` `（` |
| the sign after the last | 1044 | 25.0% | 0.006 | `，` `。` `和` `是` `：` `？` `一` `为` |
| the sign after the last | 1 | 0.6% | 0.005 | `.` |
| the sign after the last | 12 | 0.4% | 0.003 | `好的` `同时` `此外` `对于` `最后` `另外` `然而` `其次` |
| the sign after the last | 32 | 0.8% | 0.003 | `.` `段` `工作` `位于` `方向` `尺` `做出` `#` |

## Against MiniMind

On the slice MiniMind reads at 2.335 bits per character. Joined with it token by token (share 0.2; a model, since the token learner gives every next token a probability), the token learner without marks gives 2.285, with the marks found 2.281, with the marks given 2.279: gains over MiniMind alone of 0.049, 0.054 and 0.056.

## What this says

* The gap E64 located, on punctuation and function words, is partly a matter of state that can be counted on. A handful of marks of where the sentence stands is worth 0.084 bits per character to the token learner when given by hand, and 0.060 when the learner chooses them itself from its own code.
* The learner's choice is sensible in every case: it picks the script's full stop or comma, the line end, and classes of signs that open or pause a sentence.
* With characters as signs on MiniMind's text the marks found are worth less than half of the marks given. Characters are a poorer unit for this than tokens: the classes of a tree over characters mix punctuation with other characters.
* All arms here have tables a quarter the size of E64's, so their absolute numbers are a little above E64's.
* The marks are computed outside the model and handed to it. A model that keeps them itself, so that it can also write with them, is the next step in the library.
* In development after the test (`scripts/dev_found_open.py`): the learner can also find which sign closes which, by counting how often two equally frequent signs alternate. Among MiniMind's tokens it finds 《…》 surely and （…）, “…” weakly (their tokens are often merged with what follows), and the mark of what is open built from them is worth 0.007 bits per character. Given by hand, that mark is worth more; finding it well is not done.
* Development on English is in the protocol: at the layer of letters, and with classes found among words, the marks add nothing there.
* The learner is still far from MiniMind. A closing bracket still costs it several bits where MiniMind needs about one.
