# E32: feeling read from meaning images (result)

**Yes, at this size and with these lists. A valence image made from 10 good and 10 bad seed characters separates 20 held-out good characters from 19 held-out bad ones with an area under the curve of 0.99 [0.96, 1.00]. With the meaning images shuffled it is 0.53 [0.34, 0.72]. The images were built by counting neighbours in an encyclopaedia and were never told about feeling.**

[Protocol, with both word lists registered before any code](emotion_image_protocol.md) · evidence: [`result.json`](evidence/e32_emotion_image/result.json), [the valence image](evidence/e32_emotion_image/valence_image.png) · code: [`scripts/e32_emotion_image.py`](../scripts/e32_emotion_image.py)

| | AUC, held-out good against bad | Interval |
|---|---:|---|
| Meaning images | 0.989 | [0.961, 1.000] |
| Shuffled meaning images | 0.532 | [0.342, 0.721] |

One bad character (殃) had no meaning image and was dropped.

**Registered decision: valence is readable from meaning images.**

## What lies along the valence image

Among all 4,742 characters with a meaning image, the twenty furthest towards each end:

* **Bad end:** 禍 兇 醜 恨 辱 壞 凶 惡 害 侮 殺 亂 戮 損 弊 傷 此 杀 亡 懼. The first eight are seeds; the rest (harm, insult, kill, chaos, slaughter, damage, wound, death, fear) were never labelled.
* **Good end:** 福 吉 美 泰, then 卡 伊 巴 梅 迪 菲 塔 伯 萊 尼 桑 瑪 斯, then 愛.

## Reading

* The bad direction is about harm, and it generalises to characters that were not in either list.
* The good direction is partly something else. Several good seeds (美, 吉, 福, 愛, 樂) are common in transliterated foreign names, and the characters nearest that end are name characters. The protocol warned that topic could stand in for feeling; at the good end it does.
* The lists are small and were chosen by the author, and an encyclopaedia is flat in tone. What is shown is that a field built by counting holds a direction that separates these two sets almost perfectly, with ten examples of each and no gradient step. A fair test of emotion needs an independent lexicon and text in which people express feeling.
