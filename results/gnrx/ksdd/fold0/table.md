# GN-RX on KolektorSDD2, final runs (runs/repro_32gb/gnrx/ksdd/fold0)

Test split, read once. Pixel AUPRC: all real test pixels, original masks. Image AP: image score = mean of the 256 largest logits. Mean (min - max) over the seeds.

| N | Seeds | Pixel AUPRC | Image AP | Parameters | Gate passed |
|---|---|---|---|---|---|
| 0 | 10 | 0.537 (0.405 - 0.593) | 0.994 (0.986 - 1.000) | 19,024 | 10/10 |
| 5 | 10 | 0.740 (0.710 - 0.774) | 0.995 (0.980 - 1.000) | 19,024 | 10/10 |
| 10 | 10 | 0.794 (0.760 - 0.815) | 0.994 (0.984 - 1.000) | 19,024 | 10/10 |
| 15 | 10 | 0.804 (0.780 - 0.834) | 0.993 (0.986 - 1.000) | 19,024 | 10/10 |
| 20 | 10 | 0.795 (0.766 - 0.820) | 0.993 (0.981 - 1.000) | 19,024 | 10/10 |
| 33 | 10 | 0.815 (0.803 - 0.832) | 0.988 (0.962 - 0.994) | 19,024 | 10/10 |
