# Reading seal-script headwords in the Shuowen Jiezi

On 1,386 unseen headwords, trained matching against the reference dictionary recovered 893 exact short definitions, compared with 382 for fixed optical features. Restricting lookup to the training entries recovered 15. The first test gain returned 福也 for 禠. The first loss returned 幢也 for 暆, whose recorded opening is 日行暆暆也. [Results](../../references/seal_gloss_reader_result.md) · [Successful reading](examples/si.html) · [Incorrect reading](examples/yi.html)

Give the reader a cropped image of one seal character. It returns the visually selected reference, its catalogue headword, Xu Shen’s complete entry text and the compact opening clause. The optional HTML card displays the original input and the normalized reference ink side by side.

```bash
python3 -m scripts.read_seal_gloss seal.jpg --html reading.html
```

The default `open_learned` reader can use a separately catalogued EVOBC seal specimen even when the headword family was absent from encoder training. Use `--arm closed_learned` to search only the training headwords, `--arm open_optical` to use fixed foreground and edge features, or `--arm all` for every recorded control. A nonempty image receives the strongest available match. The score is an image similarity and has no calibrated interpretation as a probability.

The encoder has 114,664 trainable parameters. It saw 115,200 pairs from 5,626 training headwords in 1,200 updates on one RTX 4090 D. Of these pair presentations, 88,368 joined a CODH scan to an EVOBC atlas image of the same headword. The open gallery holds 13,371 exemplars for 6,837 headwords. A closed match on an unfamiliar headword can recover the recorded clause only when another training headword supplies the same wording. A complete dictionary lookup can additionally identify the head through an atlas exemplar. The reader is designed for isolated entries whose explanation begins with one to four Han characters followed by 也. Running text and divination accounts require separate evaluation. [Training schedule](../../references/evidence/seal_gloss_fit/recount.json) · [Registered comparison](../../references/seal_gloss_reader_protocol.md)

The query corpus consists of printed seal forms from the 1873 Chen Changzhi edition held by the Kyoto University Institute for Research in Humanities, digitized by the Tōhōgaku Digital Library and distributed in the CODH Tensho dataset under CC BY-SA 4.0. The shape atlas is drawn from EVOBC under CC BY-NC-SA 4.0. The Xu text is taken from the project's archived Shuowen transcription distributed under Apache 2.0. The research gallery retains source addresses and its constituent licenses. [CODH source and credits](https://codh.rois.ac.jp/tensho/book/TE00039/) · [EVOBC data card](../../datasets/ilm_etym/README.md) · [Shuowen transcription](https://github.com/shuowenjiezi/shuowen)

The trained parameters, search vectors, dictionary, and integrity manifest are local. Inference uses Python, PyTorch, NumPy, Pillow and safetensors on CPU. [Source](../../ilm/seal_gloss_reader.py) · [Command](../../scripts/read_seal_gloss.py) · [Terminal manifest](fit.json)
