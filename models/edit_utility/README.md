# Choosing whether to revise a pictured sentence

This model estimates whether changing a marked English sentence will improve agreement with human revisions. It takes an aligned five-band PNG and writes the answer with the pictured words. The full policy considers every proposal from the frozen visual span writer. The restricted policy chooses only between the writer’s preferred answer and the original sentence. [Registered comparison](../../references/visual_edit_utility_protocol.md)

On 256 new article families the full policy matched a human answer on **75**, the restricted policy on **95**, copying on **90**, the neural pointer on **89**, and the earlier editor on **91**. The full policy failed its registered test. Among 165 passages requiring change the pointer made 18 exact revisions, the restricted policy seven and the full policy one. Against copying, the restricted policy recovered seven cases and lost two. This secondary result needs replication. Exact match rewards only attested answers and can miss a valid paraphrase. [Full results and raw outputs](../../references/visual_edit_utility_result.md)

Run from the repository root. The scorer uses the released visual pointer and 356 visual and structural features. Calibration used 7,841 alternative answers on 508 previously assessed development pages. Only 85 alternatives gained an exact match over copying, 2,742 lost one, and 5,014 had the same outcome. The calibration fit took 19.73 seconds on one CPU core, excluding earlier optical and pointer training. The assembler copies original word pixels and ends after one editing decision. [Calibration receipt](fit.json) · [Underlying visual writer](../context_span_writer/README.md)

```sh
python3 -m scripts.write_edit_utility --page models/edit_utility/examples/gain/source.png --output /tmp/ilm-full.png
cmp /tmp/ilm-full.png models/edit_utility/examples/gain/full.png
python3 -m scripts.write_edit_utility --restricted --page models/edit_utility/examples/loss/source.png --output /tmp/ilm-restricted.png
cmp /tmp/ilm-restricted.png models/edit_utility/examples/loss/restricted.png
```

The first gain by the full policy replaces “It” with the programme title *Live & Kicking*. Its first loss replaces “Acts” with “Apostles”, changing the subject from a book to people. The restricted policy retains the original subject. Images reproduce Wikipedia contributors’ articles as distributed with the Decontextualization dataset of Choi et al., under CC BY-SA 3.0. [First gain](examples/gain/full.png) · [First loss](examples/loss/full.png) · [Original programme article](https://en.wikipedia.org/w/index.php?oldid=803758221) · [Original Acts article](https://en.wikipedia.org/w/index.php?oldid=799508580) · [Dataset](https://github.com/google-research/language/tree/master/language/decontext)
