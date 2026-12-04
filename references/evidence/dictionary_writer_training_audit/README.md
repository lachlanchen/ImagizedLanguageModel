# Independent dictionary writer exposure recount

Both terminal writers received 158,173 headword–definition presentations and the same 39,552 ordered usage–definition presentations. The broad condition saw 158,173 distinct dictionary pairs once. The repeated condition saw all 27,583 originals five times and 20,258 of them a sixth time. Independent reconstruction from the pinned native TRAIN files matched all 8,240 minibatches, their row addresses, learning rates, source and target lengths, unknown shapes, padded work and attention position-pair counts. The shared usage stream supplied 1,307,510 target events in each arm. [Registered fit](../../visual_dictionary_writer_protocol.md) · [Independent recount and input digests](training.json)

| Dictionary presentations | Broad TRAIN | Repeated TRAIN |
|---|---:|---:|
| Source events including control symbols | 688,635 | 565,474 |
| Target events including EOS | 5,161,877 | 4,818,821 |
| Input cells outside the original inventory | 872 | 0 |
| Targets receiving the fixed physical escape cost | 206 | 239 |
| Padded decoder position pairs | 2,192,609,104 | 1,906,132,525 |
| Measured update time on GPU, seconds | 56.97 | 54.21 |

Checkpoint restoration reproduced the shared initialization and both terminal state hashes. CPU rescoring used 128 regularly spaced original dictionary pairs and 128 original usage links. Mean per-definition costs at initialization were 1.89124 and 1.93290 nats per event. The final broad costs were 1.70055 and 1.73460. The repeated costs were 1.64417 and 1.69828. The maximum difference from the producer's GPU probes was 0.0000085 nats per event. These samples measure rehearsal on the original training population. [Probe and sampler implementation](../../../scripts/etym/audit_dictionary_writer_exposure.py)

The service held both exclusive write locks and used CPU affinity 0–1. Its journal showed all 33 broad checkpoint events followed by all 33 repeated events under that PID. Total reported active fit time was 127.43 seconds. The training replay ran on a single CPU and verified the assessment reservation by its separately communicated checksum. [Live resource observation](live_owner.json) · [Checkpoint order](service.json)

## Development CLI replay

Following the joint output freeze, the independent audit checked all 43 bound inputs and both archive checksums, then passed the first two source-ordered usages and their pictured head through the public CPU command for each terminal fit. All four resulting PNG byte sequences, end decisions and lengths matched the release. Both broad outputs stopped, after 7 and 16 tiles. Both repeated outputs stopped after 29 tiles. This sample checks restoration and rendering and carries no independent meaning grade. [Input and output PNG addresses](held_cli.json)
