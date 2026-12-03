# A complete pronunciation note and a wrong answer

Both examples come from the full development run. The writer received one pictured clause and the two spelling characters in a separately published dictionary field. Every image below comes from the released evaluation archive. Restoring the public model and looking up the headword reproduced both output files byte for byte. [Source-order selection and all controls](../../../references/evidence/duan_spelling_program/specimens.zip)

| Entry | Pictured clause | Pictured spelling | Whole writer output |
| --- | --- | --- | --- |
| 尚 | ![向聲。](shang/source.png) | ![時亮](shang/field.png) | ![時亮切。十部。](shang/learned.png) |
| 元 | ![始也。](yuan/source.png) | ![愚袁](yuan/field.png) | ![愚袁切。十四部。](yuan/learned.png) |

**尚** was the first complete-note gain over the earlier writer in development source order. The writer composed 時亮切。十部。 from the pictured spelling 時亮 and a learned note format. Its entire output matches Duan’s note. That sequence was absent from training.

**元** was the first referenced clause in source order and the first output that changed on exchanging the field. 始也。 states the sense “beginning.” The writer supplied a pronunciation instead of explaining that sense. [Duan’s actual note for 元](yuan/reference_0.png) · [Both reserved 言 outputs, including a wrong rhyme division](yan/README.md)

From the repository root, the following commands reproduce the two outputs.

```sh
python3 -m scripts.write_shuowen_note --headword 尚 --entry duan/711 --clause 4 --output /tmp/shang.png
cmp /tmp/shang.png models/duan_spelling_program/examples/shang/learned.png
python3 -m scripts.write_shuowen_note --headword 元 --entry duan/2 --clause 1 --output /tmp/yuan.png
cmp /tmp/yuan.png models/duan_spelling_program/examples/yuan/learned.png
```

The writer matched 42 of 891 complete reference notes. All 42 give pronunciations. Swapping the input field eliminated all 42 matches. The evaluation also included 135 clauses with no retained reference. [Scored comparisons](../../../references/evidence/duan_spelling_program/score.json) · [Source attribution](../../../datasets/ilm_etym/README.md)
