# Which factual questions can be asked of the Huayuanzhuang accounts?

**Main subject qualifies for a comparison across inscribed pieces.** Schwartz’s English edition supports a topic for 76 of 95 pictured accounts on 45 pieces. Nine pieces each carry at least two accounts with different supported topics. None of the other eleven questions meets the registered requirement. Among them, polarity comes closest to a direct reading contrast. Two pairs with almost the same sequence of signs have different polarity, on two pieces. [Registration](schwartz_proposition_protocol.md) · [Counts by tier, question and answer](evidence/schwartz_proposition/result.json) · [Codebook and question wording](evidence/schwartz_proposition/codebook.json)

## Accounts and annotations

The source release linked 95 of 968 candidate groups to numbered accounts in Adam C. Schwartz’s 2019 edition. Twelve exact transcription matches came from nine pieces. Another 83 accounts came from 49 pieces after comparison with competing alignments on the same carrier. Six pieces contribute to both tiers, for 52 distinct pieces. The remaining 873 groups lack an admitted complete attachment under these rules. Twenty of the 83 extended matches rely on a local alternative reading printed by the editor. Prior sign-model exposure includes 67 of these 83 groups in training and 11 in development. Each admitted group has an original rubbing, a separate editorial hand copy and an address for its private English rendering. [Source qualification and exposure](hyz_account_alignment_result.md) · [Earlier exact matches](oracle_inscription_semantic_sources_result.md)

One model reader coded the complete English renderings in a hash-shuffled order under opaque identifiers, then checked the account boundaries and readings on the printed pages. The reader knew the earlier HD139 rain example. Two corrections in the earlier tier restored explicit locative relations. Six in the extended tier removed three unsupported domain assignments, withheld a single predicate from two coordinated events and corrected one divination date. The ledger preserves both passes, translator-supplied material and alternative readings. Labels denote what the edition supports. A prediction about rain gives a charge and its scope. Evidence of what happened requires a separate report. For example, account 259.2 has a recorded catch in addition to the proposal. A notation that a charge was used or unused records another distinction. [Earlier corrections](evidence/schwartz_proposition/exact.corrections.json) · [Extended corrections](evidence/schwartz_proposition/expanded.corrections.json) · [Addressed features](evidence/schwartz_proposition/features.jsonl.gz)

At least one question has a strict answer on 91 of 95 accounts. There are 58 supported question instances in the earlier tier and 360 in the extended tier, or **418 of 1,140 possible instances**. A missing key in the feature ledger denotes an unresolved or unexpressed answer. The source-ordered first supported topic, 102.2, is health. Account 178.8 is the first with unresolved topic and has multiple predicates and an alternative reading. Frame metadata records 36 predictions, 24 directives, 24 proposals, two nominal expressions and one report, with eight unresolved. [Feature API](../scripts/etym/schwartz_propositions.py) · [Source-only roster for the 76 topic questions](evidence/schwartz_proposition/topic.sources.json)

## Natural contrasts

Each row counts unordered pairs with different strict answers. Dates, times, polarity and participants also require the same narrow relation. The last column gives the maximum number of within-piece pairs with no account reused. A near pair has at least four known sign IDs on each side, at most two single-sign edits, and distance at most one third of the longer sequence. All three near pairs were on the same piece as their partner. The full receipt gives cross-piece pairs, piece and account denominators, maximum disjoint counts and indeterminate distances. [Detailed counts](evidence/schwartz_proposition/result.json) · [Within-piece and near pair addresses](evidence/schwartz_proposition/contrasts.jsonl.gz)

| Question | Strict answers | Different-answer pairs | Within-piece pairs | Pieces with a contrast | Near pairs | Disjoint within-piece pairs |
|---|---:|---:|---:|---:|---:|---:|
| Main subject | 76 | 2,304 | 26 | 9 | 0 | 12 |
| Narrow relation | 80 | 3,023 | 38 | 15 | 0 | 19 |
| Divination day | 73 | 78 | 3 | 2 | 0 | 2 |
| Event day | 18 | 8 | 2 | 2 | 1 | 2 |
| Divination time of day | 2 | 0 | 0 | 0 | 0 | 0 |
| Event time of day | 6 | 1 | 0 | 0 | 0 | 0 |
| Scoped polarity | 78 | 24 | 5 | 4 | 2 | 4 |
| Weather phenomenon | 4 | 0 | 0 | 0 | 0 | 0 |
| Actor | 20 | 2 | 0 | 0 | 0 | 0 |
| Patient or theme | 52 | 78 | 3 | 3 | 0 | 3 |
| Recipient or addressee | 3 | 0 | 0 | 0 | 0 | 0 |
| Place | 6 | 1 | 1 | 1 | 0 | 1 |

Qualification requires two answer classes each supported on at least eight distinct pieces and at least eight pieces with an internal contrast. Ritual appears on 18 pieces (27 accounts), communication on 12 (14), and general prognosis on 10 (11). Five further topic classes cover the remaining 24 accounts. The 26 topic pairs involve 26 accounts, with 12 disjoint pairs. Analyzed separately, the earlier tier has zero internal topic-contrast pieces and the extended tier has seven. The first topic contrast in source order, 139.1 and 139.2, separates prognosis from weather and differs by five sign edits. Narrow relation has 15 contrast pieces, but selection is the only relation attested on eight pieces. All four weather answers concern rain, on two pieces. Polarity has 61 affirmative and 17 negative charges with opposite-polarity pairs on just four pieces. [Per-class coverage](evidence/schwartz_proposition/result.json)

- **Rain and capture.** Accounts 139.3 and 139.4 differ by one sign and have opposite rain polarity. One specifies daylight. Accounts 108.4 and 108.5 differ by two signs and oppose expectations about capture under a pursuit condition. Their English readings supply an actor and differ in modal force.
- **Timing.** Accounts 108.2 and 108.3 differ by two signs. Their pursuit is dated today or by tomorrow, with a change in the form of the charge. These are different answers about timing, and their time windows can overlap.
- **Participants and place.** Accounts 293.3 and 293.4 retain the lord and a shared divination day. The communicated theme changes from dances to songs, together with polarity. On HD296, accounts 296.2 and 296.6 distinguish sacrificial animals and event days. On HD228 the nominal accounts 228.1 and 228.17 distinguish two locations for cattle and different divination days. Neither nominal supplies an agent.
- **Isolation.** No pair differs in just the queried feature while also satisfying the registered uncertainty and framing rules. The source supports a broad topic comparison. Precise identification of a single change in polarity, participant or time remains an open reading problem. [Pair ledger](evidence/schwartz_proposition/contrasts.jsonl.gz) · [Recount](evidence/schwartz_proposition/recount.json)

## Reproduction and credit

The public ledger contains categorical codes, page and image addresses, hashes and flags. The original English renderings remain in the local Schwartz volume. Running `python -m scripts.etym.schwartz_propositions measure exact expanded` joins the two preserved first passes and corrections to the original edition addresses. `python -m scripts.etym.project_schwartz_topic_sources` rebuilds the label-free topic roster and both rubbing hashes. `python -m scripts.verify_schwartz_propositions` independently enumerates sign distances and class, pair, piece and disjoint counts in each tier and their union. This is an arithmetic and source check of one reader’s annotations. [Recount implementation](../scripts/verify_schwartz_propositions.py) · [Physical input replay](evidence/hyz_accounts/reader_replay.json)

The English interpretation is credited to Adam C. Schwartz, *The Oracle Bone Inscriptions from Huayuanzhuang East* (2019), Schwartz/JAS and De Gruyter, CC BY-NC-ND 4.0. The two original image modalities are credited to Bang Li and colleagues’ OBIMD release, CC BY 4.0. [Schwartz edition](https://doi.org/10.1515/9781501505294) · [OBIMD deposit](https://huggingface.co/datasets/KLOBIP/OBIMD/tree/4820d2f11a8f45f3347591fdcd5f6466706b0dce)
