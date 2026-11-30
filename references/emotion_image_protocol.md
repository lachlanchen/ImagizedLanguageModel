# E32: is feeling readable from meaning images? (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Question

If meaning is an image, feeling should be one too: a direction in the same field. Can the valence of a character, good or bad, be read from a meaning image that was built by counting neighbours and was never told about feeling?

## Data

* **Meaning images:** those of E25, from 8.4 million characters of Chinese Wikipedia, unchanged.
* **Labels:** two lists of 30 single characters each, written down here before any number was computed. They are the author's own choice of plainly good and plainly bad characters, which is the test's main weakness.
  * good: 好 喜 樂 愛 美 善 福 吉 榮 勝 優 佳 歡 慶 幸 甜 暖 安 康 健 富 貴 祥 順 興 旺 笑 慈 惠 恩
  * bad: 壞 悲 惡 恨 醜 兇 禍 凶 辱 敗 劣 差 哀 喪 災 苦 寒 危 病 弱 貧 賤 殃 逆 衰 亡 哭 殘 害 怨
* **Seeds:** the first 10 of each list. **Held out:** the remaining 20 of each. A character with no meaning image (seen fewer than 20 times) is dropped and counted.

## Measure

* **Valence image:** the mean unit meaning image of the good seeds minus that of the bad seeds.
* **Score** of a held-out character: the inner product of its unit meaning image with the valence image.
* **Endpoint:** the area under the ROC curve for telling held-out good from held-out bad characters, with a bootstrap over characters (2,000 resamples); and the same with the meaning images shuffled among all characters.

## Decision

* **Valence is readable from meaning images** if the lower bound of the AUC is above 0.5.
* Otherwise it is not, at this size and with these lists. There is no second list and no rerun.

## Caveat registered in advance

An encyclopaedia is flat in tone, the lists are small and hand-made, and good and bad characters may differ in topic (celebration against disaster) as much as in feeling. A pass would show that the field separates these two sets, not that it measures emotion.
