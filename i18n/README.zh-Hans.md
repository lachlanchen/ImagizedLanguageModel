[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

## 体验历史字形与字书问答

输入一个字或上传现代字形，浏览器会生成六类历史字形，并列出已有的馆藏实例。截图里，同一个视觉语言主干读了「雀」的资料页，写出《说文》原文和英文 *sparrow*。用 803 张页面单卡训练后，同时读对两项的从 0/24 提高到 9/24。完整问答在自己的运行环境中执行。[打开字形研读室](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=雀) · [运行视觉对话](https://colab.research.google.com/github/lachlanchen/EquiSymbol/blob/main/notebooks/EquiSymbol_Vision_Chat.ipynb) · [实验与限制](https://github.com/lachlanchen/EquiSymbol/blob/b4bb578c4c63d26575dc4154a6f75f233354df2c/references/historical-glyph.md)

[![研读室真实回答「雀」](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/b4bb578c4c63d26575dc4154a6f75f233354df2c/evidence/multimodal/historical-glyph/bilingual/browser.png)](https://lachlan.lazying.art/EquiSymbol/glyphs/?char=雀)

输入“尚”条的字形图像“向聲。”和反切用字“時亮”，ILM 写出了 **時亮切。十部。**，与段玉裁的注文完全一致。开发集中有注文可核对的 891 条原文里，模型完整写对了 42 条，都是注音。遇到解释字义的“元”条，它也给出了注音，答非所问。 [查看两份原始输出并运行模型](../models/duan_spelling_program/examples/README.md)

这个 696,309 参数的模型用 28,469 条英文词源记录训练，读取图片中的问题和资料，直接输出答案图像。测试时分别替换前身词和来源语言，240 个未参与训练的词族中有 237 个在四种页面上都写出了两个值并自行停止。按预定顺序检查前 12 个回答，有 9 个添加了缺乏依据的细节。可在 CPU 上运行。 [运行模型](../models/pictured_origin_prose/) · [PDF](../publication/ilm-nature/manuscript.pdf)

![ILM](../publication/ilm-nature/figures/Writing_from_two_source_facts.png)

在 32 本未参与训练的英文书上，将视觉上下文从 5 个字形扩展到 256 个，略微改善了下一个字形的预测。让模型接着自己写出的内容往下写，长上下文模型在 998 段中写对了原文开头的两个词 11 次，短上下文模型写对 13 次。改变前提会使正确答案互换，在 500 对这类题中，长上下文模型只有 6 对两题都答对。图中展示同一提示下模型实际输出的两幅图像。 [PDF](../publication/ilm-nature/manuscript.pdf) · [结果与原始图像](../references/optical_field_result.md)

![结果与原始图像](../publication/ilm-nature/figures/Writing_from_a_glyph_field.png)

在 864 本书上训练后，视觉模型在 3,949 段 LAMBADA 书摘中写对了 590 个末词，旧模型写对 109 个，词频规则写对 662 个。用模型自己的输出继续写，402 个可评测的三词片段没有一个完全吻合原文。图中保留了实际输出的像素。 [PDF](../publication/ilm-nature/manuscript.pdf) · [CLI](../models/optical_passage_selector/)

![ILM](../publication/ilm-nature/figures/Learned_passage_words.png)

在 3,949 段可评测的英文书摘中，同一视觉模型读取整个段落时猜对了 109 个末词，只看到最后 96 个字形时猜对了 56 个。一个基于词频的检索规则猜对了 662 个。 [PDF](../publication/ilm-nature/manuscript.pdf)

![ILM](../publication/ilm-nature/figures/Page_word_memory.png)

一个 182 万参数的视觉模型在单张 RTX 4090 D 上学习了 96 本书。与打乱词序相比，保留词序使模型在 16 本未见书籍上的下一个字形预测损失从 2.166 降至 1.973 比特。但在 128 个新的中译英新闻句子中，两种模型都只有一条译文获得完整语义评分。图中保留了模型自行续写的原始像素。 [论文](../publication/ilm-nature/manuscript.pdf) · [模型与用法](../models/book_order_prior/)

![字形预测与原始续写](../publication/ilm-nature/figures/Book_order_learning.png)

同一个视觉模型把回答中的 “Mom” 随着中文原图里的称呼改成了 “Harry”，也把“噩梦”写成了 “a nice dream”。每组有两种原句，两个翻译方向都要保留意思的变化。在训练语料中的句子上，77 组有 3 组通过。用模板构造的句子则有 51 组中的 46 组通过。

视觉模型现在可以接收字形库之外的印刷字形。经过 1,368 对经专业译者评审的译例训练，在包含原字形库外字形的 96 个中文新闻句子中，完整译意得分为 0/96，在仅含熟悉字形的句子中为 2/96。显示陌生字形的笔画改变了 93 幅回答图像。下图保留模型的原始输出。 [实验与权重](../references/reviewed_news_writer_result.md)

![训练前后模型实际写出的译文](../publication/ilm-nature/figures/Reviewed_news_writer.png)

![模型生成的原始图像](../publication/ilm-nature/figures/Paired_visual_answers.png)

面对未见书中的句子图像「我理解你的痛苦。」，独立视觉模型写出了「I understand your pain.」。在单张 RTX 4090 D 上，以相同的训练预算学习 147,456 组不同的双语句子后，96 道新书翻译题有 6 道完整达意；反复学习 24,576 组的对照模型为 4 道，训练前为 5 道。量化文本模型 Qwen3-8B 为 88 道。按书估计的差值区间包含零。 [实验与权重](../references/visual_training_breadth_result.md)

![原始输出](../publication/ilm-nature/figures/Visual_training_breadth.png)

[早期纠错与检索实验](../references/visual_sequence_preference_result.md) · [2/96](../references/retrieved_glyph_writer_result.md)

在一张 RTX 4090 D 上训练的模型可以看原文图像，从两张候选译文图像中选择。校正它对某些译文措辞的偏好后，两段书摘都选对的组数从 **21/96 提高到 77/96**。让模型自行写译文更难。预测原文所支持的字形片段后，受控测试中写出指定谓语的答案从 17/336 增至 43/336，但在 192 个书摘翻译请求中，只有 1 个完整传达了原意。下图是另一组 OPUS 测试中首个获认可的模型输出。 [实验结果](../references/source_supported_writing_result.md) · [运行生成或选择模型](../models/source_supported_writing/README.md)

![OPUS 原文与实际生成的译文图像](../publication/ilm-nature/figures/Source_supported_opus.png)

同一页上把问题要求的顺序颠倒，模型必须两次都写出正确的释义和历史字形。新模型在 608 组中答对 332 组，原模型为 138 组。在另一项自由翻译测试中，独立图像模型获得 1/192，文本输入的 Qwen3-8B 获得 154/192。 [研究论文](../publication/ilm-nature/manuscript.pdf) · [运行字源示例](../models/origin_instructions/README.md)

### 早期实验

给模型看一页介绍早期火车的英文资料，问谁设计了 Salamanca，它写出 **Matthew Murray designed Salamanca.** 只把原图中的人名换成 Daniel Harper，答案的主语也随之改变。在 96 篇新文章中，它读对了 25 个短答案；另一次虽然读对了建校年份，写句子时却漏掉了日期。论文第一页展示两种情况的原始输出图。 [PDF](../publication/ilm-nature/visual_language_paper.pdf) · [PNG](../models/visual_statements/examples/intervention)

另取 256 篇中英文文章，每篇有两道真人提出的问题。经对比训练的 ILM 有 34 篇两题全对，本地四位量化 Qwen3-8B 读文字时为 101 篇。在其中 64 篇上给两个模型完全相同的图片，ILM 两题全对 6 篇，Qwen3-VL-8B 为 21 篇。论文展示了实际写出的答案和错误。 [PDF](../publication/ilm-nature/visual_language_paper.pdf) · [PNG](../models/competing_facts/examples)

[![Salamanca](../publication/ilm-nature/figures/Figure_150_optical_reading_and_writing.png)](../publication/ilm-nature/visual_language_paper.pdf)

在同一张鱼类介绍页面上，模型读到俗名问题时写出“厚壳仔”，读到分类问题时写出“辐鳍鱼纲鲈形目隆头鱼亚目雀鲷科”。这个 244 万参数的模型在单张 RTX 4090 D 上训练，在 256 篇未见过的中英文短文中，有 44 篇的两道问题都答对了。上一版为零，以字节作为输入的对照模型为 52 篇，训练能耗接近。它仍然无法按要求写出“言”的历史字形。 [运行模型](../models/paired_evidence/README.md) · [阅读论文](../publication/ilm-nature/visual_language_paper.pdf)

[![Figure 145](../publication/ilm-nature/figures/Figure_145_paired_evidence.png)](https://github.com/lachlanchen/ImagizedLanguageModel/blob/203f40812f03afbdfa55cf957a56ee8cfe0f944c/publication/ilm-nature/visual_language_paper.pdf#page=2)

用图像提问，模型能用字形写出有意义的回答吗？一个 212 万参数的模型在单张 RTX 4090 D 上学会了预测未见过的中英文段落。面对如何节能的问题，它反复抄写题干。加入视觉阅读模块后，384 道真人提出的问题中有 11 道答对，同一段落的两道题全部答对的为 0/192。图 144 保留了模型实际写出的像素。 [阅读论文](../publication/ilm-nature/visual_language_paper.pdf) · [运行图像模型](../models/visual_cursor/README.md)

[![Figure 144](../publication/ilm-nature/figures/Figure_144_visual_discourse.png)](https://github.com/lachlanchen/ImagizedLanguageModel/blob/203f40812f03afbdfa55cf957a56ee8cfe0f944c/publication/ilm-nature/visual_language_paper.pdf#page=4)

清溪园和星河塔只在段首各出现一次，下文用「前者」「后者」说明票价。问题图保持相同，只换要问的地点，模型分别写出 **门票是12元的。** 和 **门票是35元的。** 旧模型两次都答 12 元。在 536 组由真实对话改写的测试里，两处地点、两种顺序的四个问题全部答对了 365 组。换成需要依靠上下文推断指代的英文成对题，两问全对的只有 1/120 组。

[![指代实验的真实回答图像与对照结果](../publication/ilm-nature/figures/Figure_143_story_mentions.png)](https://github.com/lachlanchen/ImagizedLanguageModel/blob/203f40812f03afbdfa55cf957a56ee8cfe0f944c/publication/ilm-nature/visual_language_paper.pdf#page=6)

客人问北京贵都大酒店的价格和地址。早期模型找对了两项资料，却把 1354 元写成了地址。让写作模型在落笔时知道当前要表达哪项事实，它给出了「价格是1354元。地址是在北京西城区广安门内大街217号。」这个 333,850 参数的模型在单张 RTX 4090 D 上从头训练，直接接收图片，写出答案图片。在 37 道真人双项问题中，两项资料都与正确属性对应的答案从 24 道提高到 36 道。冻结模型后追加的 14 道题通过了 12 道。若要求把先提到的属性放在第二项，18 组语序测试全部失败。[运行模型](../models/chinese_two_fact/README.md) · [论文阅读版](../publication/ilm-nature/visual_language_paper.pdf) · [数据与失败实例](../references/chinese_two_fact_result.md)

[![同一道问题的真实答案图像、属性对应得分与语序测试](../publication/ilm-nature/figures/Figure_141_two_fact_figure.png)](https://github.com/lachlanchen/ImagizedLanguageModel/blob/203f40812f03afbdfa55cf957a56ee8cfe0f944c/publication/ilm-nature/visual_language_paper.pdf#page=8)

同一家餐馆、同一张资料卡。换个问法，模型分别写出了“营业时间是周一至周日 11:00-21:30。”和“地址是西四南大街60号(近缸瓦市)。”这两个回答都是模型生成的图像。单张 RTX 4090 D 从 5,097 轮真人中文对话训练了这个 157 万参数的模型。515 道留出问题中，507 道给出了正确资料值；擦除问题后是 237 道。同规模字节模型是 508 道。另有一些回答虽然数值正确，句子仍然不通顺。[运行模型](../models/chinese_card_reply/README.md) · [阅读论文](../publication/ilm-nature/visual_language_paper.pdf) · [查看实际输出与错误](../references/chinese_card_reply_result.md)

一个拥有 118 万参数的模型从古文图像中读取指定汉字，用图像写出英文释义。「言及之而不言」的末字，模型写成 speak；「有是言也」的「言」，它写成 speech。在同字异义的对照中，《论语》有 213/566 对两义全对，《楚辞》有 82/403 对。按邻近字形计数的方法分别答对 211 和 104 对。模型在一张 RTX 4090 D 上从头训练。 [运行模型](../models/visual_word_senses/README.md) · [实验结果](../references/visual_word_sense_result.md)

[![119 · ILM](../publication/ilm-nature/figures/Figure_119_visual_word_senses.png)](../publication/ilm-nature/manuscript.pdf#page=160)

模型直接读中文问题和小说片段的图像，再用图像写出两个分句。在《西游记》和《红楼梦》的测试中，分别有 34/48 和 42/48 个回答与参考图像完全相同。例如，它能按提问顺序写出「行者引路，而三藏上馬。」。在 60 个留作评估的汉字字族中，有 9 个字族在所有排列下都写对了甲骨文和金文。换用英文问题后，两部小说分别只答对 2/48 和 10/48。 [运行模型](../models/grounded_ink_editor/README.md) · [结果与实例](../references/grounded_ink_writing_result.md)

[![118 · ILM](../publication/ilm-nature/figures/Figure_118_grounded_ink_editor.png)](../publication/ilm-nature/manuscript.pdf#page=159)

这个有 8600 万参数的视觉模型直接阅读《国语》的段落和问题图像。在 56 个中文问题中，它答对了 38 个。把两个人名互换后再次提问，模型在 14 段中有 4 段四问全对，原模型为 3 段，两个名字权重相同的对照模型为 2 段。英文提问答对 16 题，没有一段四问全对。示例返回原文中「密康公」和「恭王」的字形。 [Guoyu · ILM](../models/optical_role_reader/README.md) · [38/56](../references/optical_role_adapter_result.md)

[![116 · ILM](../publication/ilm-nature/figures/Figure_116_optical_role_adapter.png)](../publication/ilm-nature/manuscript.pdf#page=157)

这个含 64,666 个参数的阅读模型接收问题和中文段落的图像，直接截取原文中的字形作答。在 6,439 个段落上训练后，面对两部预留小说，它在各 452 道题中答对了 104 道中文题和 45 道英文题。仅用人工答案训练的模型分别答对 81 道和 48 道。同一段落换一个问题后，两题都答对的情况仍然很少。 [ILM · 64k](../models/book_span_distillation/README.md) · [104/452](../references/book_span_distillation_result.md)

[![113 · ILM](../publication/ilm-nature/figures/Figure_113_book_span_distillation.png)](../publication/ilm-nature/manuscript.pdf#page=154)

把作品署名表做成图像，再交换两个人的分工，视觉模型在 256 组比较中有 175 组答对了交换前后的两个角色，对照模型答对 19 组。在 12 篇新故事中，两者都没有完整答对一组。把两个问题分别配上对应的图录片段后，模型在 8 次测试中有 2 次按要求的顺序再现了「言」的四种历史字形。 [↗](../references/individual_clause_writer_result.md)

[![111 · ILM](../publication/ilm-nature/figures/Figure_111_individual_clause_writer.png)](../publication/ilm-nature/manuscript.pdf#page=152)

在图像形式的作品署名中交换两个人名后，8700 万参数的模型在 256 组比较中有 165 组能按两种提问顺序正确作答。训练样本相同、答案独立分配的对照模型通过了 5 组。在另行撰写的故事中，两个模型均未通过 24 组比较中的任何一组。 [结果与原始输出图像](../references/role_change_writer_result.md) · [运行模型](../models/role_change_writer/README.md)

剔除预留的 DRCD 材料并重新训练后，扩大候选范围的阅读器在359道开发集问题中精确答对234道，通用阅读器答对242道。此前的 DRCD 评测使用了预留测试段落。 [结果与数据来源更正](../references/span_list_result.md)

[![97 · 战国史](../publication/ilm-nature/figures/Figure_97_span_list.png)](../publication/ilm-nature/manuscript.pdf#page=138)

在384道新评测的中文阅读题中，模型合并四个阅读器对图像答案的预测，精确答对285道，与通用阅读器持平。在128组人名互换测试中，它完全答对63组，专项阅读器答对79组。 [结果与权重](../references/span_choice_result.md)

[![道地的 · 96](../publication/ilm-nature/figures/Figure_96_span_choice.png)](../publication/ilm-nature/manuscript.pdf#page=137)

在中文图文段落中交换两个人名后，只用似然目标训练的模型在 128 段中有 79 段能用两种语序正确回答全部问题，原模型为 29 段。在人工编写的 48 道问题上，两种语序都答对的题数从 34 降至 28。 [实验结果与模型](../references/participant_margin_result.md)

[![松窗 · 95](../publication/ilm-nature/figures/Figure_95_participant_margin.png)](../publication/ilm-nature/manuscript.pdf#page=136)

在人工编写的 48 道中文问题中，模型有 34 道能按要求用两种语序写出正确事实。它能正确写出《秋潮》的作曲人。另一首歌的测试显示，交换作曲人和作词人后，模型仍可能答错人名。 [实验结果与模型](../references/pictured_relation_result.md)

[![秋潮 · 94](../publication/ilm-nature/figures/Figure_94_pictured_relation.png)](../publication/ilm-nature/manuscript.pdf#page=135)

模型用 26,890 条中文图像样本学习辨认陈述中的主体、关系和对象，在 48 道真人撰写的问题中写出了 33 个完整正确的句子。另一个逐字形生成的模型在其中 31 题上能按两种指定语序作答。在电影介绍的例子中，模型在原文上正确写出了导演和编剧，但在人名互换后多抄了一段原文。 [实验结果与模型](../references/role_binding_result.md)

[![93 · 雨巷来信](../publication/ilm-nature/figures/Figure_93_role_binding.png)](../publication/ilm-nature/manuscript.pdf#page=134)

把图像文章中的两个人名互换，模型能跟着改答案吗？在 136 道角色组合未曾出现在双句训练中的问题上，模型先识别提问顺序，再调用同一个图像书写模型，正确写出了 70 组双句答案。此前一次写完两句的模型只答对 3 组。电影手册的例子也保留了一个错误：两句话都清楚可读，却把导演和编剧都写成了同一个人。 [实验结果与模型](../references/grounded_proposition_result.md)

[![图 92 · Film credits](../publication/ilm-nature/figures/Figure_92_grounded_proposition.png)](../publication/ilm-nature/manuscript.pdf#page=133)

谁画了地图，谁需要问路？改进后的模型给出了两个不同的人名。在另外 64 道图像问题中，它准确答出了 42 个人名。它也能按指定顺序写出「言」的甲骨文和金文。不过，在需要写出输入中未出现字形的 128 道新开放题中，没有一个回答与参考答案完全相符。 [实验结果与模型](../references/pointing_causal_writer_result.md)

[![言 · 91](../publication/ilm-nature/figures/Figure_91_pointing_causal_writer.png)](../publication/ilm-nature/manuscript.pdf#page=132)

图中的短文交代了谁画地图、谁迷了路。模型答对了画图的人，但问它谁需要问路，它又说了一遍画图的事。在 300 道答案需要写出题面以外字形的问题中，即使给出前面正确的答案，模型也只在 18 道题上选对了第一个新字形。 [实验结果与回答原图](../references/causal_glyph_writer_result.md)

[![同一张地图，两个问题](../publication/ilm-nature/figures/Figure_90_causal_glyph_writer.png)](../publication/ilm-nature/manuscript.pdf#page=131)

模型现在能按图片中的提问，以相反顺序写出「言」的甲骨文和金文。在未参与训练的字例上，采用熟悉的问法时，96 组测试中有 94 组的两种顺序均正确。换用新的字例和问法后，正确组数为 16。 [结果与实际输出](../references/ordered_page_writer_result.md)

[![言 · 89](../publication/ilm-nature/figures/Figure_89_ordered_page_writer.png)](../publication/ilm-nature/manuscript.pdf#page=130)

**从字形图像阅读和作答.** 在关于两个人物的 64 道题中，模型用常规中文字体答对 46 道，换成粗体后答对 41 道。以文本作答的本地 Qwen3-8B 答对 55 道。换用训练中未见的楷体后，模型只答对了一道。 [运行模型](../docs/visual-page-responder.md)

[![图 88：实际输入的字形与模型的回答](../publication/ilm-nature/figures/Figure_88_font_invariant_reader.png)](../publication/ilm-nature/manuscript.pdf#page=129)

**同一句话里的两个人，模型分得清吗？** 模型正确写出了盖茨大楼的捐赠者和建筑师。在 864 对问题中，有 100 对的两个答案都正确。另有 24 个新情境交换了人名，模型没有一个情境全部答对，本地 Qwen3-8B 全部答对了其中 20 个。 [结果与模型用法](../references/shared_sentence_writer_result.md)

[![图 86：同一句话、不同的问题和回答原图](../publication/ilm-nature/figures/Figure_86_shared_sentence_writer.png)](../publication/ilm-nature/manuscript.pdf#page=127)

**为什么会答错人？** 在 387 道中文「谁」字问句中，模型读整段答对 62 道，按字形重合度选一句后答对 116 道。随机分配额外训练答案的对照模型用同一方法答对 127 道。图 85 展示了一个真实错误：题目问发明者，模型却写出了地名。 [结果与用法](../references/inverse_role_writer_result.md)

[![图 85：选句与回答](../publication/ilm-nature/figures/Figure_85_inverse_role_writer.png)](../publication/ilm-nature/manuscript.pdf#page=126)

**模型能写对人物吗？** 换用新名字和补语后，模型完整写对了 404 句中的 368 句。把名字换成金文「秦」「楚」，32 句中有 24 句写对；问题中去掉名字、只给条件让模型指出是谁时，32 个答案均未写对。图 84 展示了同一问题下的一次张冠李戴和一次正确回答。 [结果与模型用法](../references/visual_role_writer_result.md)

[![图 84：含金文字形的两段材料及模型的实际回答](../publication/ilm-nature/figures/Figure_84_visual_role_writer.png)](../publication/ilm-nature/manuscript.pdf#page=125)

**模型能从字形中读出什么？** 面对同一句「她喝了一口□。」，当上文中的饮料从水换成茶时，模型也把答案从「水」改为「茶」。结合神经网络和相邻字形统计的方法准确补出了 2,947 处缺文中的 651 处。但在交换两个人物角色的 48 组对照中，没有一组的两次判断都正确。 [实验结果与运行命令](../references/visual_inference_writer_result.md)

[![图 83：两段上文、同一句缺字句和模型写出的两个答案](../publication/ilm-nature/figures/Figure_83_visual_inference_writer.png)](../publication/ilm-nature/manuscript.pdf#page=124)

<!-- paired-writing-status:start -->
完成 512 次更新的去空白对比实验仍未实现可靠抄写：OCR 完全匹配为训练集 6/32、验证集 10/32（清晰参考图为 27/32、28/32）。原始输出可见漏字和字母重复。训练时间由 795.624 秒降至 287.182 秒，但语言理解及达到实用质量时的效率仍未得到证明。 [全部 64 个原始输出](../references/paired_padding_result.md).
<!-- paired-writing-status:end -->

当前状态：图像语言生成仍未达到可用标准。最新的解码器损失对照实验使用32道已见训练题，两组逐像素完全一致的自主回答均为0/32；解码器敏感损失使前景F1从对照组的85.984%降至70.009%。即使给出正确的前文，F1也仅为92.430%和75.116%；直接提供答案编码时，两组的解码重建均达到99.9953%。四项修复标准全部未通过，不再扩大这一训练方案。这些是图像一致性指标，不是语义正确率，尚无通过可用性验证的ILM检查点。[完整结果及全部原始图片](../references/decoder_metric_v82_result.md)。 论文已纳入补充说明39和可编辑的图S16。 另一个外部图像生成器基线未经本地训练，OCR完全匹配为复制请求0/12、问答0/8（参考图OCR校准18/20），全部40张原始输出均已保留。 [FLUX.2-klein-4B](../references/image_edit_baseline_result.md).



[![LazyingArt banner — apps and four buddies](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# Imagized Language Model (ILM)

一段真人写的餐馆推荐给两家店分别打了 4.7 分和 4.8 分。保持段落和问题不变，只换所问餐馆的名称，模型写出了两张不同的答案图像：“评分是4.7分。”和“评分是4.8分。”这个模型有 486,442 个参数，在一张 RTX 4090 D 上训练。把留出对话中的两段话拼在一起，交换两家店和段落先后次序，539 组中有 472 组的四个答案全对。擦除店名位置信息后是 0 组。另写的 12 段双地点短文中，两问都答对的有 5 段。遇到“前者收 12 元、后者收 35 元”时，它把两张票都答成了 12 元。[七页论文](../publication/ilm-nature/visual_language_paper.pdf) · [用 PNG 运行模型](../models/prose_fields/README.md) · [数据与字节模型对照](../references/prose_fields_result.md)

[![同段换店名的两张原始答案图、对照实验和指代失败的实例](../publication/ilm-nature/figures/Figure_142_prose_fields.png)](https://github.com/lachlanchen/ImagizedLanguageModel/blob/203f40812f03afbdfa55cf957a56ee8cfe0f944c/publication/ilm-nature/visual_language_paper.pdf#page=7)

面对同一句「舉杯邀明月」，图像模型在被问到举起什么时写出 **cup**，被问到邀请谁时写出 **moon**。这句诗在早期训练中出现过。在另外留出的 971 句中，有 247 句的每个动词和宾语都定位正确，并写对了每个宾语的英语释义。交换训练中的宾语后仅有 11 句达标。若一句话的所有自然问法均未出现过，则 21 句中没有一句全部答对。 [运行模型](../models/questioned_events/README.md) · [实验结果](../references/questioned_events_result.md)

[![126 · ILM](../publication/ilm-nature/figures/Figure_126_questioned_events.png)](../publication/ilm-nature/manuscript.pdf#page=167)

用英语描述动作时，图像模型在 268 组文言短句中有 44 组能找到两个宾语，并写出正确的英语释义。旧模型答对了 11 组。在蒲松龄作品中另选的 10 组里，新模型有 4 组能选对两句，但没有一组写对两个答案。图 125 展示了问到桃子时的实际输出。 [运行模型](../models/visual_action_meaning/README.md) · [实验结果](../references/visual_action_meaning_result.md)

[![125 · ILM](../publication/ilm-nature/figures/Figure_125_visual_action_meaning.png)](../publication/ilm-nature/manuscript.pdf#page=166)

同一页上有「焉得仁」和「策其馬」。用英语问得到什么，模型写出 **benevolence**；问鞭策什么，就写出 **horse**。在 1,691 张留出的页面中，有 703 张在两种行序和两种问法下都能找对位置、写对两个宾语。在 188 张相同页面上改用近义表达后，全部答对的页数从 95 降至 7。 [运行模型](../models/pictured_action_lookup/README.md) · [实验结果](../references/pictured_action_lookup_result.md)

[![124 · ILM](../publication/ilm-nature/figures/Figure_124_pictured_action_lookup.png)](../publication/ilm-nature/manuscript.pdf#page=165)

模型读取文言文和问题的图像，用图像写出英语答案。对于「還其珠」，它能按问题写出 **return** 或 **pearl**。这个约 140 万参数的模型在 40 对留出的语境中，有 31 对能分辨「之」的代词义和动词义，分别写出 *it* 和 *go*；打乱训练答案后为 4 对。在另两本书的 29 个片段中，只有 1 个片段的四道课堂问题全部答对。 [运行模型](../models/pronoun_writer/README.md) · [实验结果](../references/pronoun_writer_result.md)

[![122 · ILM](../publication/ilm-nature/figures/Figure_122_pronoun_writer.png)](../publication/ilm-nature/manuscript.pdf#page=163)

给模型看“執大象”和一张问题图片，问动词，它写出 **hold**；问宾语，它写出 **image**。在 539 个测试片段中，有 230 个片段的八道中英文问题全部答对。把输出限定为训练中见过的释义后，增至 247 个。换成日常问法，准确率仍然很低。 [运行模型](../models/asked_gloss/README.md) · [实验结果](../references/asked_gloss_result.md)

[![120 · ILM](../publication/ilm-nature/figures/Figure_120_asked_gloss.png)](../publication/ilm-nature/manuscript.pdf#page=161)

利用问题图像的表示定位答案后，MLQA 的 412 道英语问题中，准确摘录数从 17 增至 41。中英文合计 824 次提问，独立生成模型根据摘录给出 111 个完全正确且自行结束的回答，直接阅读原页面时为 90 个。 [↗](../references/question_evidence_transfer_result.md)

[![108 · ILM](../publication/ilm-nature/figures/Figure_108_question_evidence_transfer.png)](../publication/ilm-nature/manuscript.pdf#page=149)

从零训练的视觉编码器在 374 段小说中正确配对了 364 段的中英文问题。在另外五部作品的 92 次提问中，阅读模型准确摘录了 31 次，生成模型根据摘录给出了 19 个完全正确的回答。 [↗](../references/bilingual_book_intervals_result.md)

[![107 · ILM](../publication/ilm-nature/figures/Figure_107_bilingual_book_intervals.png)](../publication/ilm-nature/manuscript.pdf#page=148)

用 642 个模型曾答错的例子训练后，视觉模型在另外六部中文作品的 144 次提问中给出了 31 个完全正确的图像回答。36 段文字中，有 0 段的两道题用中英文提问时都答对了。 [↗](../references/stopped_book_preference_result.md)

[![106 · ILM](../publication/ilm-nature/figures/Figure_106_stopped_book_preference.png)](../publication/ilm-nature/manuscript.pdf#page=147)

在另外四部中文作品的 34 段文字上，加强首字训练的模型对 136 次中英文提问给出了 31 个完全正确的回答。没有一段的四次提问全部答对。 [↗](../references/first_glyph_book_result.md)

[![105 · ILM](../publication/ilm-nature/figures/Figure_105_first_glyph_book.png)](../publication/ilm-nature/manuscript.pdf#page=146)

针对同一篇中文小说片段，用中英文分别提两个问题。双语模型在 374 篇中有 3 篇四问全对，训练时调换英文问题的对照模型为 0 篇。在 XQuAD 中，双语模型有 1/227 篇四问全对。 [结果与原始回答](../references/bilingual_novel_result.md)

[![104 · BiPaR](../publication/ilm-nature/figures/Figure_104_bilingual_novel.png)](../publication/ilm-nature/manuscript.pdf#page=145)

训练时改变笔画粗细和字形比例后，模型在花园明朝体的 394 道中文阅读题中从答对 15 道提高到 43 道。197 篇文章中有 6 篇两问全对。在另一组同字体的 XQuAD 阅读题中，227 篇均未做到两问全对。 [结果与原始回答](../references/stroke_scale_result.md)

[![103 · HanaMin](../publication/ilm-nature/figures/Figure_103_stroke_scale.png)](../publication/ilm-nature/manuscript.pdf#page=144)

将另选的中文材料排成训练时未使用的 HanaMin 字体，图像模型在 394 道阅读题中准确回答了 15 道，只做字体增强训练的模型答对 3 道。197 篇文章中有 0 篇两问全对。离线字形目录还支持按字头查询，例如输入「中」即可要求模型用图像给出指定的古文字形。 [运行模型与字形目录](../models/typeface_writer/README.md)

[![102 · 中](../publication/ilm-nature/figures/Figure_102_typeface_writer.png)](../publication/ilm-nature/manuscript.pdf#page=143)

对 98 篇中文材料的图像各提两个不同的问题，蒸馏模型在 196 问中准确回答了 72 问，常规训练模型答对 63 问。两个模型都是 11 篇两问全对。同样的材料以文本输入 Qwen3-8B 时，有 55 篇两问全对。 [实验结果与模型](../references/interval_teacher_result.md)

[![101 · 72/196](../publication/ilm-nature/figures/Figure_101_interval_teacher.png)](../publication/ilm-nature/manuscript.pdf#page=142)

同一个模型直接读取字形图像，在 359 道中文阅读题中准确回答了 114 道，还能按要求的先后顺序从图卡中写出「言」的甲骨文和金文。在另选的 128 篇材料中，每篇各有两问，模型有 15 篇两问全对，抽取式阅读模型则有 49 篇。 [运行图像问答模型](../models/mixed_visual_answers/README.md)

[![100 · 言](../publication/ilm-nature/figures/Figure_100_mixed_visual_answers.png)](../publication/ilm-nature/manuscript.pdf#page=141)

模型直接读取汉字图像。在三种新问法下，它对每次年份改动都能给出正确的人名和年份，单段材料通过了 34/64 组，双段材料通过了 8/48 组。在 359 道题材更广的人工阅读题中，7 道答案与参考完全一致。

[![98 · 1993 → 1994](../publication/ilm-nature/figures/Figure_98_page_evidence.png)](../publication/ilm-nature/manuscript.pdf#page=139)

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-research-orange)
![Focus](https://img.shields.io/badge/focus-text--as--image-0A7EA4)
![Paradigm](https://img.shields.io/badge/paradigm-predictive%20visual%20field-16835B)
![License](https://img.shields.io/badge/license-unspecified-lightgrey)
![Domain](https://img.shields.io/badge/domain-historic%20etymology%20%7C%20glyph%20models-2F80ED?logo=github)

ILM 研究如何把语言作为**可见书写图像**来学习和生成：从图像进入连续视觉状态，
再直接回到图像，不把隐藏的符号序列当作语言核心。


最新接口检查：将同一批页面从1024缩放到原生432尺寸后，冻结的预训练模型英文回答完全正确数从0/32升到11/32；两个已训练适配器在432尺寸下均只有5/32。接口存在实质问题，但仍未实现独立生成图像答案的ILM。

[2026-11-07: English result and full evidence](../references/native_reader_geometry_result.md)

2026-11-08 实测：128次更新后的完整评估已结束，全部384张原始答案图像均已检查。初始模型和最终模型在已见、保留问题两组中的OCR完全一致答案数均为0/32，计入原始数据允许的其他答案后仍为零。保留组的复制完全一致数从19/32降到16/32。预先规定的六项要求全部未通过，尚未证明语言学习。

[结果及证据范围](../references/native_paired_qa_learning_result.md)

## 看古文图像，写现代汉语

这个含 203 万个参数的模型在独立测试篇章中完整抄出了全部 2,045 段可渲染的原文。要求改写为白话时，2,048 个译文中有 30 个与参考图像完全一致。其中一例保留九个字形，新写两个字，把“薨”改成了“去世”。按整体字形编辑距离衡量，简单的局部改写方法仍然更好。 [运行模型](../models/visual_edit_zh/README.md) · [对照输出与参考图像](../publication/ilm-nature/figures/Figure_48_visual_edit.png)

## 从图表读取历史字形

给定四行字形图表，在针对训练时未见字族的 9,600 个中英文问题中，模型有 9,565 次按指定顺序返回了正确字形。「言」的示例可以直接输出甲骨文和金文图像。 [运行示例](../models/pictured_idiom_zh/README.md) · [Fig. 42](../publication/ilm-nature/figures/Figure_42_historical_plates.png)

## 看上下文，写出缺失的成语

这个有 212 万个参数的模型读取空缺两侧的文字图像，再逐字画出成语。在 22,907 个验证样本中，134 个答案与原文完全一致。其中 100 个样本的上下文里连答案的一个字都没有。按相邻字统计训练集频次的基线方法答对了 1,012 个。

[运行模型](../models/pictured_idiom_zh/README.md) · [图 40](../publication/ilm-nature/figures/Figure_40_pictured_idioms.png)

训练时加入阅读器的指导后，模型在 22,907 个样本中答对 378 个；只用原文答案追加相同轮数训练，答对 292 个。在另外 9,135 个此前未使用的样本中，两种方法分别答对 163 个和 125 个。 [图 41](../publication/ilm-nature/figures/Figure_41_writer_transfer.png)

联合训练视觉阅读器和书写器后，模型在 17,555 个新的中文填空中完整写对了 433 个，原模型写对 276 个，局部计数基线写对 789 个。 [Fig. 43](../publication/ilm-nature/figures/Figure_43_expression_preference.png)

## 从汉字图像中选出答案

一个小型阅读模型用两个 CPU 线程训练了 64 秒，在留出的中文篇章上答对了 1,788 道题中的 269 道，输出的完整答案图像与参考答案逐像素相同。把问题遮成空白后，只答对了 18 道。另一套自由书写模型仍未能写出可读的「言」字演变说明。通用书写能力和千倍训练效率仍待验证。

![从汉字图像中选出答案](../publication/ilm-nature/figures/Figure_34_visual_reading_writing.png)

[运行阅读模型](../references/visual_extractive_reading_result.md) · [论文](../publication/ilm-nature/manuscript.pdf)

在 3,170 道中文问题中，阅读模型有 565 次在原文中选对了答案片段。书写模型用另一种字体准确写出了 124 个完整答案。针对同一支乐队的两个问题，它分别写出了「前卫金属」和「1996年」。

![跨字体书写答案](../publication/ilm-nature/figures/Figure_38_grounded_detail.png)

[跨字体书写答案](../references/grounded_detail_writing_result.md)

## 从上文生成下一个汉字

在 668 个开发集上下文中，先预测整字的粗略布局，使与已知非空字形逐像素相同的输出从 198 个增至 649 个。两种模型都只有 18 次写出了原文中的下一个字。询问「言」的演变时，新模型反复写出形似数字零的符号。

![从上文生成下一个汉字](../publication/ilm-nature/figures/Figure_37_shared_layout.png)

[实验结果与训练模型](../references/shared_layout_writing_result.md)

## 此前的续写实验

2026-11-13

完整序列实验已完成 **13,766 条序列、41,298 次更新和 6,108,741 个目标字形位置**。全部 **732 张输出图像**均在参考答案评分前完成审阅。最终模型在比例排版提示下获得 **7/32 个严格完整正确答案、0/16 组双题同时正确、14/32 个可读答案，以及 0/12 个连贯完整的长篇书籍续写**。预先注册的标准及涵盖四种问答擦除对照的独立审计均未通过。

训练使用一张 RTX 4090，峰值已分配显存为 **18.568 GiB**。部署模型总计 **7,578,390,003 个参数**，包含继承的基础模型权重；本次训练更新 **20,212,225 个参数**。结果来自重复使用的开发集，由一名模型审阅者评判，未经独立人工复核。可用的轻量 ILM 及同等质量下的效率优势仍未得到证明。

[完整结果](../references/visual_continuation_learning_result.md) · [工程目标](../docs/first-imagized-language-model-goal.md) · [固定实验方案](../references/visual_continuation_full_protocol.md)

## 较早的 V35 结果

![V35 实测结果：完整的栅格输入与栅格输出模型生成了会随提示变化的痕迹，但复制和指令绑定均未通过](../publication/ilm-image-native/figures/causal_glyph_flow_v35_result.png)

V35 是一个 `129,092,738` 参数的中文视觉语言模型。它在一张 RTX 4090
上完成了全部 `22,000` 次 BF16 更新，耗时 `2.770` 小时，峰值显存
`2.899 GiB`。部署路径只接收书写像素和视觉掩码，并直接生成和重读栅格；运行时
不使用 tokenizer、Unicode/字符 ID、OCR、检索、视觉码本或教师模型。

实测结论为 **`not-qualified`**。正确提示下的复制准确率为 `0.3125%`，指令
准确率为 `0.1116%`，且低于打乱提示的对照。视觉因果与语义栅格门分别仅通过
`5/12` 和 `5/9`。输出非空且会响应提示变化，但其字形损坏，未与目标答案绑定，
因此封存测试集没有开启。

V35 采用迁移学习：V34 连续书写编解码器是本项目工作，因果核心则初始化自外部
PIXAR 检查点。PIXAR 是明确署名的外部基础，并非本项目贡献。“独立”只表示部署
产物可自包含运行，不表示所有组件均从零训练。详见[英文实测报告](../references/causal_glyph_flow_v35_result.md)、
[实现说明](../docs/causal-glyph-flow-v35.md)和[论文](../publication/ilm-image-native/ilm-image-native.pdf)。

## 早期受限提示实验：V23 视觉关系电路通过

![V23 实测结果：六帧图像提示经过视觉匹配、操作门、源字形路由和冻结的图像规范化器，输出一帧答案图像](../publication/ilm-image-native/figures/visual_relation_circuit_v23_result.png)

V23 是本仓库第一个通过完整证据链的“图像提示到图像答案”实验。学生只接收六张
`32x32` 书写图像并输出一张 `32x32` 答案图像；部署路径中没有字符串、token、
Unicode ID、OCR、字形查询、答案索引或外部语言模型。

在唯一一次获准的冻结评估中，98 个未见汉字、1,024 个样本和 4,096 个提示变体的
二选一正确率为 `0.99829`，查询切换为 `0.99609`，操作切换为 `0.99707`，输出
字形 top-1 为 `0.99463`，像素 F1 为 `0.78478`。查询盲与操作盲对照对各自看不到
的因素保持严格零切换，说明候选模型确实使用了两种可见信息。

这个结果只证明固定六角色、二组绑定、同/异关系的视觉提示跟随，不等于开放式语言
理解。V24 将去掉固定帧角色，读取可变长度的二维图像文字流，并在重读第一帧输出后
生成第二帧。完整证据见[英文 V23 结果记录](../docs/visual-relation-circuit-v23-result.md)。

## 早期研究基线：预测视觉场的起点

![预测视觉场架构](../publication/ilm-image-native/figures/predictive_visual_field_paradigm.png)

RFLM V7 证明了现有结构的一个关键问题：不应让同一个像素 flow 同时推断下一项
语言身份并完成笔画渲染。V7 将完整上下文 top-1 从 `1.20%` 提升到 `2.31%`，
超过 last-only (`2.02%`) 和 unigram (`1.86%`)，但仍远低于 bigram
(`13.58%`)。归一化目标对数概率增益从 `-0.9066` 改善到 `-0.2155`，但仍为
负值；32 格自主输出仍不可读。因此，**V7 作为语言模型未通过验收**。

下一代 PVF 将“预测下一连续视网膜状态”与“把该状态绘制为墨迹并重新读取”分开。
部署时没有最近字符检索，也没有字符输出表。严格边界仍是：`书写像素 -> 连续视觉
动力学 -> 墨迹像素`；学生不接收 token、Unicode ID、OCR、视觉码本或外部语言
模型。PVF 是可证伪的 V8 假设，不是已经实现的能力。

> 该仓库有意将可复现的语源流程与面向长跨度的 ILM 实验并置。

## 📌 概览

该仓库目前有三条互相关联的主线：

1. 视网膜流图像原生语言建模及严格的训练外评估。
2. 保留来源证据的历史中文字形语源数据摄取。
3. 为复现而保留的早期字形、码本、扩散、folio 与 InkStream 对照基线。

本 README 记录三条主线，并将语源流程作为一等公民、可复现的路线保留。

## 🔗 关键链接

| 区域 | 路径 |
|---|---|
| 概念文档 | `docs/imagized-language-model.md` |
| 当前工程目标 | `docs/first-imagized-language-model-goal.md` |
| 研究档案与实验证据 | `references/image-native-language-model-research.md` |
| 代码计划与指标 | `docs/ilm-visual-diffusion-code-plan.md` |
| Embedding "color" 计划 | `docs/embedding-color-plan.md` |
| 开发说明/计划 | `docs/development-plan.md` |
| 语源模块 readme | `ilm/etymology/README.md` |

## ✨ 特性

- 🏺 来自 `hanziyuan` 与 `chineseetymology` 风格来源的语源数据摄取。
- 🌐 稳健的 AJAX + HTML 摄取流程，带有重试、节流与缓存。
- 🧩 分阶段标注的字形提取，包含 `<img>` 与 CSS `background-image` data URI。
- 🗃️ SQLite 支持的字符/字形元数据存储，以及文件系统资源布局。
- 🖥️ Tornado Web UI，可进行临时摄取与图库预览。
- 🔤 多语言 token 图像的字形渲染工具。
- 🧠 Product-code 风格的 embedding/码本模块。
- 🧱 句子 frame 打包与 diffusion/inpainting 训练与评估脚本。
- 📊 嵌入与流程检查的报告与可视化脚本。
- 📄 `publication/` 下的 LaTeX/PDF 发布素材。

## 🧱 项目结构

```text
.
├── README.md
├── AGENTS.md
├── configs/
│   ├── color.yaml
│   └── diffusion.yaml
├── docs/
├── i18n/
├── ilm/
│   ├── code/
│   ├── data/
│   ├── datasets/
│   ├── db/
│   ├── diffusion/
│   ├── encoders/
│   ├── english_tiles/
│   ├── etymology/
│   ├── frames/
│   ├── models/
│   └── utils/
├── scripts/
├── publication/
├── assets/
├── logs/
└── *.ipynb
```

## 🧰 先决条件

| 要求 | 说明 |
|---|---|
| Python `3.10+` | 核心运行时 |
| `pip` | 安装依赖 |
| 可选 GPU | 有助于运行 PyTorch CUDA 训练脚本 |
| 可选 LaTeX 工具链 | 用于构建发布物 |

假设说明：目前尚无单一的根级依赖锁定/规范文件（如 `pyproject.toml`、`requirements.txt` 等），因此依赖关系需根据 import 和脚本使用推断。

## ⚙️ 安装

### 最小安装（语源工具链）

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install requests beautifulsoup4 tornado
```

### 扩展安装（建模/训练工作流）

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install requests beautifulsoup4 tornado pyyaml numpy pillow matplotlib torch
```

若某个具体脚本需要额外依赖，请按该脚本报出的导入错误逐一安装。

## 🚀 使用方式

### 快速开始：历史字形摄取（CLI）

1. Hanziyuan（推荐）：仅字符 AJAX 流程

```bash
PYTHONPATH=. python scripts/ingest_etymology.py --site hanziyuan --char 中
```

2. ChineseEtymology（直接 URL）

```bash
PYTHONPATH=. python scripts/ingest_etymology.py --site chineseetymology --url "https://www.chineseetymology.org/CharacterEtymology.aspx?characterInput=%E4%B8%AD"
```

3. 批量文件摄取（每行可为 `char\turl`、`url` 或 `char url`）

```bash
PYTHONPATH=. python scripts/ingest_etymology.py --from-file urls.txt
```

### 输出

| 输出类型 | 位置 |
|---|---|
| 文件 | `data/historic/glyphs/<char>/<stage>/<label>.<ext>` |
| 缓存 | `data/historic/cache/*.html` |
| 数据库 | `data/historic/etymology.sqlite3` |

### Web 演示（可选）

```bash
PYTHONPATH=. python scripts/serve_etymology.py
```

打开 `http://127.0.0.1:8888`，选择站点并输入一个字符（例如 `中`）。

### 礼貌抓取与站点约束

- 抓取器使用按主机节流、带退避重试与缓存。
- 保持延迟 `>= 0.5s`，避免突发请求，并遵守站点条款/robots/授权约束。
- 不要绕过付费墙或交互式保护。
- 如果你看到 `403`/`429`，请放慢速率后稍后重试。

### 额外的 ILM 工作流

这些脚本均已存在并是仓库可见面向研究的流程的一部分，但它们是研究流程，可能需要本地预先准备的数据集/检查点。

1. 数据下载与预处理

```bash
python scripts/download_alpaca.py --outdir data/raw
python scripts/download_corpora.py --out data/raw
python scripts/sample_paragraphs.py --out data/processed/test_100.jsonl
python scripts/build_images_common_freq.py --out data/processed/images_common_freq --size 128 --en 5000 --zh 5000
```

2. 字形数据库生命周期

```bash
python scripts/glyphdb_init.py --db data/glyphdb/glyphs.sqlite3
python scripts/glyphdb_ingest_index.py --db data/glyphdb/glyphs.sqlite3 --index data/processed/images_common_freq/index.tsv
```

3. Code/color 模型训练

```bash
python scripts/train_color_codes.py --config configs/color.yaml
python scripts/train_codes_from_qa.py --en-json data/raw/alpaca_en.json --zh-json data/raw/alpaca_zh.json --epochs 1
python scripts/train_ilmglyph_codes.py --en data/raw/alpaca_en.json --zh data/raw/alpaca_zh.json --out artifacts/ilm_glyph_train
```

4. Diffusion/inpainting

```bash
python scripts/train_diffusion.py --config configs/diffusion.yaml
python scripts/train_inpaint_frames.py --ckpt-code artifacts/ilm_glyph_train/ckpt_epoch1.pt --out artifacts/inpaint
```

5. 评估与报告

```bash
python scripts/eval_color_codes.py --checkpoint artifacts/color_codes_e1.pt
python scripts/eval_diffusion.py --checkpoint artifacts/diffusion_unet.pt
python scripts/eval_qa_retrieval.py --checkpoint artifacts/color_codes_qa.pt
python scripts/report_ilmglyph_pipeline.py --ckpt artifacts/ilm_glyph_train/ckpt_epoch1.pt --lang en --text "hello world"
```

## 🧩 配置

主要 YAML 配置文件：

- `configs/color.yaml`
  - 数据路径：`data/processed/images_common_freq/index.tsv`
  - 模型/code 参数：`d_glyph`、`d_code`、`K`、`C`、temperature/anneal
  - optimizer/log 设置

- `configs/diffusion.yaml`
  - 输入 JSONL：`data/processed/test_100.jsonl`
  - frame/grid 与模型规模设置
  - 训练掩码比例范围与 checkpoint 设置

在支持的情况下，可用 CLI 标志覆盖配置（如 `--epochs`、`--batch-size`、`--lr`）。

## 🧪 示例

- 构建单个英语 tile 字形：

```bash
python scripts/build_english_tile_glyph.py "language" artifacts/language_tile --save-tensor
```

- 使用训练完成的检查点运行 inpainting 演示：

```bash
python scripts/inpaint_demo.py \
  --ckpt-code artifacts/ilm_glyph_train/ckpt_epoch1.pt \
  --ckpt-inpaint artifacts/inpaint/ckpt_epoch1.pt \
  --lang en \
  --text "the quick brown fox jumps" \
  --mode infill \
  --out artifacts/inpaint_demo
```

- 从 Hanziyuan 批量摄取常见字符：

```bash
PYTHONPATH=. python scripts/bulk_ingest_hanziyuan.py --limit 200 --resume
```

## 📝 开发备注

- 这是一个研究型仓库，同时包含稳健 CLI 与探索性成果（包括 notebook 与原型脚本）。
- 大文件输出应写入 `data/` 和 `artifacts/`（二者均在 `.gitignore` 中）。
- 发布源码与 PDF 位于 `publication/`；辅助构建脚本为 `scripts/latex_build.sh`。
- 协作与流程约定记录在 `AGENTS.md`。

## 🛠️ 故障排查

- `ModuleNotFoundError: ilm...`
  - 从仓库根目录运行脚本。
  - 对需要本地包解析的脚本使用 `PYTHONPATH=.`。

- 数据/index/checkpoints 的 `FileNotFoundError`
  - 先运行前置的数据/构建脚本。
  - 确认默认项存在，例如 `data/processed/images_common_freq/index.tsv` 与 `data/processed/test_100.jsonl`。

- CUDA/设备问题
  - 用脚本参数/配置改为 CPU（`device: cpu` 或 `--device cpu`）。

- 缺少依赖错误
  - 按照具体脚本的 import 路径安装所需依赖（`torch`、`pyyaml`、`Pillow` 等）。

- 抓取时出现 HTTP `403` / `429`
  - 提高 `--delay`，稍后重试，并保持抓取行为礼貌。

## 🗺️ 路线图

- 在语源优先快速起步之外，继续完善 text-as-image ILM 的训练/评估 runbook。
- 改进环境可复现性（统一、权威的依赖规范）。
- 扩展研究脚本与 pipeline glue 的测试/CI 覆盖。
- 在分层码本、diffusion 目标与可控通道上持续迭代。
- 统一 `docs/`、脚本帮助文本与发布素材中的文档。

更深入的概念与分阶段规划细节可参见：

- `docs/imagized-language-model.md`
- `docs/ilm-visual-diffusion-code-plan.md`
- `docs/development-plan.md`

## 🤝 贡献

- 按 `AGENTS.md` 的约定执行（原子提交、变更后推送、代码中不包含凭证）。
- 将相关修改聚合为聚焦提交，并使用规范化提交信息。
- 优先使用可复现的脚本调用，明确传入标志和输入路径。
- 进行抓取相关修改时，保留节流/缓存行为及站点尊重约束。

## 📄 许可证

仓库当前未包含顶层许可证文件。

假设说明：在维护者添加 `LICENSE` 文件前，请将该项目按未明确指定许可证的研究代码对待。


## ❤️ Support

<!-- support:start -->
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
<!-- support:end -->
