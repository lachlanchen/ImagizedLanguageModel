# Reading two oracle-bone images as participants in pictured English events

The optical reader returned the correct actor and undergoer images for **42 of 96 events under both assignments** of 言 and 中. It found both heads on 52 of the same 96 English originals. The position-only control scored 0/96 in each condition. Success required exact matches to both complete word images at the marked predicate. The English dependency labels defined the two roles throughout. [Registered test](optical_event_specimens_protocol.md) · [Case records and paired counts](evidence/optical_event_arguments/specimens.json)

| Reader | Original English | 言 as actor, 中 as undergoer | 中 as actor, 言 as undergoer | Correct under both assignments |
|---|---:|---:|---:|---:|
| Optical | 52/96 | 42/96 | 42/96 | 42/96 |
| Position only | 0/96 | 0/96 | 0/96 | 0/96 |

Replacing the English heads changed at least one optical prediction index on 27 events. Of the 52 English successes, 39 remained correct and 13 lost a role. Three English failures became correct, leaving 41 failures in both conditions. Exchanging the two historical images then left both role distributions identical on all 96 events. On the 42 successes, the reader selected the same two positions and returned the newly assigned image at each. The position control chose absence for the undergoer on all 96 events, each of which had an expressed undergoer. These results measure the use of unfamiliar images as participant names in English syntax. The historical meanings of the two signs and the reading of inscriptions remain untested. [Predictions, distributions and gold positions](evidence/optical_event_arguments/specimens.json)

## First success and first failure in release order

- **First optical success.** In `PUD/PUD/n01005024#3`, the marked predicate was “face” in “We face a lot of competition”. The annotated heads were “We” and “lot” at zero-based positions 1 and 4. The reader selected (1, 4) on the original and on both substitutions, returning (言, 中) and then (中, 言).
- **First optical failure.** In `PUD/PUD/n01001013#4`, the marked predicate was “follow”. The annotated heads were “who” and “transitions” at positions 2 and 6. On the English input the reader returned “who” and an empty crop. With either assignment it returned two empty crops, selecting the absence index 18 twice. This was also the position control’s first failure. The control had zero successes under both assignments. [Source pages and answer crops](evidence/optical_event_arguments/specimens.zip)

## Selection and verification

The first 429 predicate records in the registered English PUD release yielded 96 eligible events. Of the 333 exclusions, 322 had an absent head and 11 repeated a head’s word image. Both substitutions retained the marked predicate and every other source word. The historical tiles came from EVOBC rows 61,020 (言) and 3,062 (中), zero-based. Their decoded 32 × 32 pixels matched the published specimens. English PUD is distributed under CC BY-SA 3.0. The EVOBC images are credited to Guan et al. under CC BY-NC-SA 4.0. [PUD source and licence](https://github.com/UniversalDependencies/UD_English-PUD/tree/6e328e8195c04a297c1e375d21fe663be1ce6178) · [Specimen provenance](evidence/visual_span_specimen/README.md)

The run used one CPU core. A separate readback checked release order, all 288 source views and all 446 distinct archived PNGs. Reloading the two frozen readers reproduced all 1,152 role distributions, selected indices and crops. The 384 English role selections and their probabilities at the selected and labelled positions matched the primary prediction ledgers. Each image hash in the case record names a ZIP member `<sha256>.png`. [Evaluator](../scripts/evaluate_event_specimens.py) · [Case record](evidence/optical_event_arguments/specimens.json) · [PNG archive](evidence/optical_event_arguments/specimens.zip)
