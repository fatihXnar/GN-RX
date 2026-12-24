# Inference cost per image, batch 1, float32 (GPU: NVIDIA GeForce RTX 5090; CPU: one thread)

| Input | Model | Parameters | GFLOP | GPU ms | CPU ms |
|---|---|---|---|---|---|
| 256 x 256 | PaDiM | 2,782,784 | 2.87 | 1.82 | 61.7 |
| 256 x 256 | PatchCore | 24,862,528 | 18.38 | 4.88 | 542.9 |
| KolektorSDD2 | PaDiM | 2,782,784 | 8.21 | 1.84 | 171.1 |
| KolektorSDD2 | PatchCore | 24,862,528 | 52.51 | 6.16 | 1522.7 |
| 256 x 256 | EfficientAD-S | 8,057,856 | 75.89 | 2.12 | 818.7 |
| KolektorSDD2 | EfficientAD-S, resized | 8,057,856 | 75.89 | 2.12 | 818.8 |
| KolektorSDD2 | EfficientAD-S, tiles | 8,057,856 | 227.68 | 4.37 | 2469.8 |
| 256 x 256 | GN-RX | 19,168 | 0.69 | 0.94 | 48.2 |
| KolektorSDD2 | GN-RX | 19,168 | 1.76 | 1.28 | 149.6 |

PatchCore: the nearest-neighbour search (torch.cdist, bank of 16,384) is not in the GFLOP.
