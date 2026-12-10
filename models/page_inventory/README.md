# Writing a historical caption from a pictured question and page

This CPU model writes a caption from the evidence visible on a structured etymology page. Its recurrent writer emits caption glyphs, copies original specimen images and printed meanings, and decides when to stop. The default question reader matches fragments of the prompt image to familiar questions. Each operation has a printed instruction selected by testing which answers it elicited on training pages.

From the repository root, replay a held English question with the bundled inputs.

```sh
python -m scripts.write_character_history \
  --page models/page_inventory/examples/confirmed-absence/page.png \
  --question models/page_inventory/examples/confirmed-absence/question.png \
  --output /tmp/ilm-history-reply
```

Open `answer.png` in the new output directory. It contains the writer's original glyph stream. The same directory stores the question, page, selected cue, action trace, stop decision and model hashes. This example asks for all forms and the meaning of 犹 after its small-seal row was removed. The replay reproduces the published answer byte for byte. [Source page](examples/confirmed-absence/page.png) · [Output](examples/confirmed-absence/answer.png)

For local catalogue lookup, the default database is `data/chinese_origin_library_v1/origin.sqlite3`. The published page example above works independently of it.

```sh
python -m scripts.write_character_history --character 言 \
  --question-text '請說明「言」的演變，並依次展示甲骨文、金文和小篆。' \
  --output /tmp/ilm-yan-reply
```

Lookup uses one distinct representative per available stage and the eligible meaning note. Use `--entry` to disambiguate a catalogue entry. A typed question is rendered before inference. Page mode expects the published row layout and questions use aligned 32-pixel cells. `--reader direct` bypasses cue selection. `--reader fragments` uses the first training cue per operation. Select `--weights models/page_inventory/matched.safetensors` to run the matched control. The default reader checks that its calibrated cue selection belongs to the loaded weights and question bank.

Try `--character 馬` with the question `請說明「馬」的演變，並依次展示甲骨文、金文和小篆。`. The catalogue files this entry under 马 and records 馬 as its traditional spelling. Both spellings reproduce the same answer PNG using oracle J22129, bronze B14610 and small seal S06958. Lookup tries the exact headword first, then checks the spellings attached to individual entries. Where several match, the command lists the available headword and entry choices. Compare the printed forms with the [Academia Sinica character database](https://chardb.iis.sinica.edu.tw/evolution.jsp?cid=26160).

On a fresh panel the model passed all six page edits on 32/32 full-history trials per language. The wordings were two fixed English and two fixed Chinese requests for this operation. The model frequently included unwanted information on Chinese list requests. The published failure preserves the original output. [Measurements, sources and limitations](../../references/page_inventory_result.md) · [Question that excludes commentary](examples/confirmed-scope-error/question.png) · [Incorrect reply](examples/confirmed-scope-error/answer.png)

The two from-scratch checkpoints, pictured cue bank and writer-specific selections are included here. The training implementation reads the local historical catalogue. Its retained-run guard protects the published measurements. [Training code](../../scripts/train_page_inventory.py). The frozen calibration and evaluation scripts are linked through the registration and results. [Selection and confirmation protocol](../../references/history_cue_calibration_protocol.md)

For a printed request in another typeface, pass the original question strip directly. This example asks for the full history of 言 using the same two named stages as the corresponding bronze-only request. The output directory keeps the original request, the normalized strip, the chosen cue and the actual answer pixels.

```sh
python -m scripts.write_character_history --page references/evidence/history_prompt_face/page.png --question references/evidence/history_scope_transfer/uming-full-request.png --normalize-question-face --modifier-model models/shared_stage/shared-stage.npz --output /tmp/ilm-yan-full
```

Substitute `uming-bronze-request.png` and a fresh output directory for the single bronze specimen. On six new Chinese UMing scope pairs this setup returned both correct answers on all three pages for three pairs. English Serif and Chinese UKai each scored zero complete pairs. [Full comparison and original PNGs](../../references/visual_history_scope_transfer_result.md)
