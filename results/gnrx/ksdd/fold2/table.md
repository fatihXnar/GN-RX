# GN-RX on KolektorSDD2, final runs (runs/repro_32gb/gnrx/ksdd/fold2)

Test split, read once. Pixel AUPRC: all real test pixels, original masks. Image AP: image score = mean of the 256 largest logits. Mean (min - max) over the seeds.

| N | Seeds | Pixel AUPRC | Image AP | Parameters | Gate passed |
|---|---|---|---|---|---|
| 0 | 10 | 0.443 (0.276 - 0.588) | 0.961 (0.945 - 0.990) | 19,024 | 10/10 |
| 5 | 10 | 0.695 (0.652 - 0.737) | 0.971 (0.952 - 0.986) | 19,024 | 10/10 |
| 10 | 10 | 0.746 (0.705 - 0.771) | 0.983 (0.956 - 1.000) | 19,024 | 10/10 |
| 15 | 10 | 0.762 (0.724 - 0.790) | 0.974 (0.953 - 0.993) | 19,024 | 10/10 |
| 20 | 10 | 0.792 (0.760 - 0.829) | 0.993 (0.966 - 1.000) | 19,024 | 10/10 |
| 33 | 10 | 0.800 (0.783 - 0.821) | 0.990 (0.937 - 1.000) | 19,024 | 10/10 |
