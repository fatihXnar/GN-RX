# GN-RX on KolektorSDD2, final runs (runs/repro_32gb/gnrx/ksdd/fold1)

Test split, read once. Pixel AUPRC: all real test pixels, original masks. Image AP: image score = mean of the 256 largest logits. Mean (min - max) over the seeds.

| N | Seeds | Pixel AUPRC | Image AP | Parameters | Gate passed |
|---|---|---|---|---|---|
| 0 | 10 | 0.534 (0.423 - 0.644) | 0.986 (0.976 - 0.992) | 19,024 | 10/10 |
| 5 | 10 | 0.802 (0.761 - 0.832) | 0.995 (0.971 - 1.000) | 19,024 | 10/10 |
| 10 | 10 | 0.827 (0.803 - 0.852) | 0.995 (0.977 - 1.000) | 19,024 | 10/10 |
| 15 | 10 | 0.826 (0.744 - 0.849) | 0.996 (0.992 - 1.000) | 19,024 | 10/10 |
| 20 | 10 | 0.840 (0.794 - 0.881) | 0.993 (0.984 - 1.000) | 19,024 | 10/10 |
| 33 | 10 | 0.859 (0.830 - 0.889) | 0.995 (0.984 - 1.000) | 19,024 | 10/10 |
