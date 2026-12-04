# Chinese source information in the first four English glyphs

With an empty English history, the ordered writer matched all four opening glyphs of the first linked translation on **32 of 128 external Mandarin sources**. Substituting the archived opening vector from the next Chinese source in release order matched one. The two conditions succeeded on different sources, giving 32 paired gains, one loss and 95 common misses. All four reference glyphs on every source were in the native motor inventory. Every opening decision reproduced the corresponding archived output PNG. [Registered comparison](ordered_translation_opening_protocol.md) · [Case-level decisions and scores](evidence/ordered_translation_opening/result.json)

| English position | Correct with own source | Correct with exchanged source | Own NLL, nats | Exchanged NLL, nats |
| --- | ---: | ---: | ---: | ---: |
| First | 65/128 | 15/128 | 2.669 | 7.996 |
| Second | 66/128 | 21/128 | 2.378 | 6.539 |
| Third | 60/128 | 22/128 | 2.452 | 6.072 |
| Fourth | 39/128 | 15/128 | 3.335 | 6.126 |
| All | 230/512 | 73/512 | 2.708 | 6.683 |

The actual source gained 188 individual glyph decisions and lost 31. Both conditions matched 42 decisions and missed 251. Across sources, the actual source matched more glyphs on 71, tied on 38 and matched fewer on 19. It gave lower mean negative log likelihood to the reference opening on 101 sources and higher loss on 27. Neither the references nor the motor decisions included EOS in these four positions.

The source comparison shows that the Chinese picture influences which English glyphs the model favors before it has emitted any text. The result concerns four positions, one fixed exchange and one reference wording per source. Complete translation and acceptable alternative wordings require separate evaluation. [Frozen source outputs](evidence/visual_ordered_translation/freeze.json) · [CPU scoring code](../scripts/compare_ordered_translation_openings.py)
