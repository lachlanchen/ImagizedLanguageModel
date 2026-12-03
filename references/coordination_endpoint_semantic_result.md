# Meaning and grammar in the first 32 DiscoFuse revisions

Two masked model reviewers credited **12 of 32 learned-endpoint replies** as both grammatical two-sentence answers and faithful to the whole source. They credited 10 one-word replies and 11 boundary replies. The learned writer gained six complete replies and lost four against the one-word control (descriptive two-sided exact sign p = 0.754). Against the boundary writer it gained three and lost two (p = 1.00). The source register and rubric preceded these judgments. The native exact scores and all writer outputs already existed. [Registration](coordination_endpoint_semantic_protocol.md) · [Original output freeze](evidence/coordination_endpoint/freeze.json)

| Both reviewers passed, of 32 | Learned endpoint | One-word endpoint | Boundary |
|---|---:|---:|---:|
| Two grammatical sentences | 15 | 11 | 16 |
| Whole-source meaning | 25 | 20 | 23 |
| Agency and participant roles | 28 | 24 | 29 |
| Scope of qualifications | 25 | 25 | 24 |
| Both grammar and whole meaning | 12 | 10 | 11 |

The learned writer gained five whole-meaning credits and lost none against the one-word control. It gained four and lost two against the boundary writer. Reviewers scored grammar and meaning separately, so an unchanged single sentence could retain meaning while failing the requested two-sentence form. [All per-arm and paired counts](evidence/coordination_semantic/result.json)

**Two exact reference answers lost source meaning according to both reviewers.** Fifteen pages had an emitted answer matching the complete reference. The learned writer matched all 15, and each comparator matched four. Each distinct source–answer pair received one vote per reviewer, regardless of how many writers emitted it. On row 50009 the source names the Slave Dynasty under Bakhtiyar Khilji as the agent of both the invasion and the sack of Nalanda. In the exact split, the first sentence leaves the invader unnamed and the second attaches the agent to the sack. On row 50041, Main Roads Western Australia both controls and maintains the listed roads. The exact split ends the first sentence at “controls” and supplies the roads as the object of “maintains” only. The references on the other 17 pages did not occur among the three answers and received no semantic vote. [Source and answer catalogue with both reasons](evidence/coordination_semantic/catalogue.jsonl) · [Original masked PNGs](evidence/coordination_semantic/panel_images.zip)

The first whole-meaning loss in release order was the boundary answer on row 50001. The source dates Alexander’s conquest of Cyrene to 331 BC. The answer ends its first sentence at “Alexander the Great” and begins the second “In 331 BC and fell”. Both reviewers found that the date had become detached from the conquest. [Transcriptions and image addresses](evidence/coordination_semantic/catalogue.jsonl)

| Agreement across 60 distinct source–answer pairs | Agreed | A passed, B failed | A failed, B passed |
|---|---:|---:|---:|
| Grammar | 60 | 0 | 0 |
| Whole-source meaning | 53 | 1 | 6 |
| Agency | 55 | 0 | 5 |
| Scope | 55 | 3 | 2 |
| Complete | 60 | 0 | 0 |

The 96 original arm outputs yielded 60 distinct pairs and 92 distinct PNGs. Each reviewer received a separate random order and separate opaque IDs. Their submitted hashes matched the originals frozen together at `c8319340`. Independent recounting by image pair reproduced every arm total, paired gain and loss, disagreement and exact-reference count. Every transcript reproduced the native word tiles. [Ballot seal](evidence/coordination_semantic/ballot_seal.json) · [Independent verification](evidence/coordination_semantic/verification.json)

Both reviewers were familiar with earlier splitting experiments. Laplace had graded related output and worked on an earlier training census, and recognized the Congress, Jackson and Brown passage. Mill had prepared source **and reference** data for earlier WikiSplit studies and had graded earlier panels. Mill recognized sources recurring within this packet and could not confidently identify a previously graded source–answer pair. The organizer prepared the current DiscoFuse source roster, reviewed the native exact scorer and knew the aggregate exact outcome. Both reviewers report judging without access to current arm identities, references, aggregate scores or one another’s ballots. These are model judgments on 32 consecutive original sources from a rule-generated corpus. Independent human validation and generalization to other pages remain open. [Laplace’s declaration](evidence/coordination_semantic/A_familiarity.txt) · [Mill’s declaration](evidence/coordination_semantic/B_familiarity.txt)
