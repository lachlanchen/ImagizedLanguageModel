# E25: meaning images built by counting, and what a shape says about meaning (result)

**The registered measure fails: by it, a character's semantic component is not predicted from its meaning image (−0.76 bits). The descriptive numbers show a real but modest link: the ten characters with the most similar meaning images name the right semantic component for 14.0 % of characters, against 4.3 % for the commonest component and 1.9 % with the images shuffled. The meaning images themselves are good: their nearest neighbours are close in meaning.**

[Protocol, registered before any code](meaning_image_protocol.md) · evidence: [`result.json`](evidence/e25_meaning_in_shape/result.json), the images in `meaning_images.npz` · code: [`ilm/meaning_image.py`](../ilm/meaning_image.py), [`scripts/e25_meaning_in_shape.py`](../scripts/e25_meaning_in_shape.py) · theorems: `superpose_merge`, `superpose_order_free`, `readout_crosstalk` in `Associative.lean`

## The meaning image

Each of 4,742 characters seen at least 20 times gets a 32×32 field: its positive pointwise mutual information with the 1,024 most frequent characters standing within two positions of it. One pass over 8.4 million characters, no gradient step, no label.

Nearest meaning images, as recorded:

| Character | Ten nearest |
|---|---|
| 河 river | 江 湖 海 淮 溪 岸 镇 浦 沿 沟 |
| 鐵 iron | 路 線 铁 營 與 鋼 電 網 橋 軌 |
| 說 say | 稱 讀 寫 從 说 證 將 認 讓 講 |
| 病 illness | 毒 疾 染 滋 菌 症 疫 瘤 患 感 |

Related characters also look alike as pictures: mean cosine similarity is 0.23 to 0.55 within six groups of four related characters and 0.16 across groups ([figure](../publication/ilm-theory/nature/figures/meaning_images.png)).

## The registered test

3,495 characters have a meaning image, a semantic component and a phonetic component. Each character's label is predicted from the votes of its ten nearest meaning images, leave-one-out.

| Label predicted from meaning images | Labels | Bits (registered measure) | Neighbour vote names it | Commonest label | With images shuffled |
|---|---:|---|---:|---:|---:|
| Semantic component | 323 | −0.76 [−0.88, −0.64] | 14.0 % | 4.3 % | 1.9 % |
| Phonetic component (control) | 1,289 | −2.52 [−2.61, −2.42] | 4.2 % | 0.6 % | 0.03 % |

Semantic − phonetic: +1.76 bits [+1.61, +1.91].

**Registered decision: no.** The rule required the semantic figure to be above 0. It is above the phonetic control and above the shuffled images (−2.74), but below 0.

## Reading

* **The estimator is at fault for the sign, as in E20's control.** It gives the ten votes a fixed weight against the background, so whenever the neighbours do not carry the label it loses about log₂ 11 bits, and that loss outweighs the gains. A measure that could pass would have compared against the shuffled images, and I did not register that. The decision stands as registered.
* **What the numbers show.** Meaning learned from use and the meaning part of a shape agree about three times more often than chance, and far more than use agrees with the sound part. The semantic component is a coarse and partly historical category (water, wood, speech, metal), so a modest link is what one should expect.
* **Meaning as image is workable.** A field built by adding up neighbours puts river words beside river words and disease words beside disease words. It merges across texts by addition and does not depend on their order, which the theorems state exactly.
