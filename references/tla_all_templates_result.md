# A different training template cannot activate the Egyptian writer’s edit rule

None of the 128 held-out hieroglyphic sentences admits an edit under the frozen bilingual analogy rule, even if the writer can select any of its 12,712 training translations. The exhaustive search examined **1,627,136 query–template pairs**. The closest training sentence had already fallen back to copying in every case. This follow-up was specified after observing those fallbacks and used only the pictured sources and training bank. [Protocol](tla_all_templates_protocol.md) · [Counts](evidence/tla_all_templates/result.json) · [Per-source ledger](evidence/tla_all_templates/coverage.jsonl.gz)

| Among 813,568 template comparisons per cohort | Development | Test |
| --- | ---: | ---: |
| Outside the permitted source substitution | 805,760 | 805,909 |
| Source substitution admitted | 7,808 | 7,659 |
| Admitted substitutions with an independent training witness | 0 | 0 |
| Sources with a possible German edit | 0/64 | 0/64 |

The writer requires a second bilingual training example pair showing the same directed Egyptian substitution. Both members must come from outside the component containing the proposed template, and neither can duplicate the template or query source. Of the 38,782 pairs that supplied training rules, only 16 had both members outside the largest component, which contained 12,138 of the 12,712 training rows. An independent reverse search restored every eligible old source span and looked it up among all training templates. None of the 15,467 admissible query–template changes matched any of the 19,082 learned directed sign substitutions. That failure occurs before checking the witness component or German wording. A learned selector operating on these same templates would therefore inherit the same zero edit coverage. [Released model and independent training checks](../models/tla_analogical_writer/README.md) · [Search implementation](../scripts/audit_tla_template_coverage.py) · [Independent inverse search](evidence/tla_inverse_templates/verification.json)

The German wording and its semantic fidelity played no part in the search. A copied sentence can still convey the meaning of a new inscription. The representative reading panels assess that possibility. A system that learns lexical correspondences from parts of a sentence would have a different set of possible translations. [Translation assessment protocol](tla_translation_assessment_protocol.md) · [Structural theorem and its assumptions](hieroglyph_analogy_theory.md) · [Independent check of the 128 original template decisions](evidence/tla_analogy_trace/recount.json.gz)
