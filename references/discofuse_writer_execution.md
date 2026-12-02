# Running the paired visual writer on one RTX 4090

The comparison fits two 510,898-parameter visual writers on the same million Wikipedia families. The ordinary writer sees each example twice. The paired writer sees the original and a matching change to the source and answer. Its input is a stream of optical word runs. At each output step it places ink copied or edited from the pictured page or frozen bank, starts a new clause, or stops. Corpus addresses are bookkeeping for identical images. The model takes 200 optical features per word and never embeds corpus word IDs. [Registered scientific comparison](discofuse_paired_writer_protocol.md) · [Data source and licence](https://github.com/google-research-datasets/discofuse)

Run the data compiler with `python -m scripts.etym.prepare_discourse_twins`. Once its manifest exists, the training owner checks the saved hashes. A working checkout with the prepared data can start or resume the serial comparison with the following command.

```bash
tmux new-session -d -s ilm-discourse-writer 'bash scripts/run_discourse_twins.sh'
```

Each update contains 16 families and 32 source/answer views. Both arms use the same random initialization, seed 261203, and one sequential pass. AdamW has weight decay 0.01 and unit gradient clipping. The learning rate warms over 200 steps and decays by cosine from 0.001 to 0.0001. Output log likelihood sums all optical routes for the same surface. Normalization includes every word, break and final stop. A complete arm makes 62,500 updates. The 24-hour limit applies separately to each arm.

The owner waits for the earlier fit to release the shared GPU lock. Check `artifacts/discofuse_paired_writer/owner.log` and the arm's `progress.jsonl` for actual exposure. Checkpoints record the source byte offset, optimizer, random states, code and dataset hashes, and elapsed time. Output lives in each arm's `evaluation/raw.zip` with its scores in `evaluation/result.json`. The complete inference export consists of `model.safetensors`, `motors.zip` and `complete.json` in the arm's directory. Once these exist, a new pictured sentence in the same aligned 32-pixel cell format can be split with the following command.

```bash
python -m scripts.evaluate_discourse_twins write --arm paired --page source.png --output answer.png
```

The CPU integration check used the published DiscoFuse example about Douglas and Pidgeon and a source/target name exchange. Every one of 26 parameter tensors received finite gradients. A single update raised the two supplied-answer log likelihoods from −96.588 and −96.586 to −88.790 and −88.786. Reloading the compact motor bank reproduced the input features and the first ten free output steps in exact pixels. These results check the implemented training and standalone inference paths. Language quality is measured by the terminal free outputs and the held binding panel.

To follow the fit, open the two fixed training examples in `training_samples/<families>/` for each arm. Each folder preserves both prompts, their targets and the unaltered answers for the original and edited pages, along with that model state. The fixed exposures are initialization and 10,000, 100,000, 250,000, 500,000 and 1,000,000 families. These are training examples for inspecting repetition, grammar and stopping. The terminal development panel supplies the held results.

After the primary development results and dictionary packet have been delivered, the same reporting process runs the exact word-ranking comparison on CPU. Its 128 fixed exchange families contribute 512 correct-page witness positions per trained writer. The full sum includes all candidate surfaces, all aliases, the clause break and stop. Results and actual source checksums are written to `witness-ranking/result.json` under the run directory. On three training families at initialization, the maximum error in total probability was 1.27×10⁻⁷; full enumeration and the sparse training scorer differed by at most 2.93×10⁻⁷ nats. The first emitted action and its likelihood matched native free decoding on all six source pages. Terminal quality awaits the fitted weights. [Prospective measurement](discofuse_witness_rank_protocol.md)
