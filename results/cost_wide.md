# Cost of GN-RX (gnrx, em RX, head center, trim 0.9, d 4, gate 0, act gelu)

Parameters: 19,168; RX dimension 15. CPU: Intel64 Family 6 Model 198 Stepping 2, GenuineIntel (20 logical cores); GPU: NVIDIA GeForce RTX 5090; torch 2.15.0+cu132.

| Device | Image | Batch | ms per image | Encoder share | Megapixels per second | Reference ms | Speed-up | Max logit difference |
|---|---|---|---|---|---|---|---|---|
| CPU, 1 thread | 128 x 128 | 1 | 8.59 | 90% | 1.91 | 15.34 | x1.8 | 1.0e-06 |
| CPU, 1 thread | 256 x 256 | 1 | 43.06 | 56% | 1.52 | 62.81 | x1.5 | 9.5e-07 |
| CPU, 1 thread | 384 x 384 | 1 | 92.52 | 57% | 1.59 | 153.83 | x1.7 | 1.4e-06 |
| CPU, 1 thread | 768 x 768 | 1 | 599.85 | 36% | 0.98 | 775.88 | x1.3 | 3.8e-06 |
| CPU, 20 threads | 128 x 128 | 1 | 9.12 | 67% | 1.80 | 8.20 | x0.9 | 1.1e-06 |
| CPU, 20 threads | 256 x 256 | 1 | 16.90 | 69% | 3.88 | 18.47 | x1.1 | 2.0e-06 |
| CPU, 20 threads | 384 x 384 | 1 | 31.76 | 65% | 4.64 | 34.85 | x1.1 | 1.6e-06 |
| CPU, 20 threads | 768 x 768 | 1 | 127.31 | 60% | 4.63 | 149.79 | x1.2 | 2.1e-06 |
| GPU (NVIDIA GeForce RTX 5090) | 128 x 128 | 12 | 0.10 | 326% | 162.39 | 0.55 | x5.5 | 7.2e-07 |
| GPU (NVIDIA GeForce RTX 5090) | 256 x 256 | 3 | 0.44 | 299% | 149.55 | 2.32 | x5.3 | 7.2e-07 |
| GPU (NVIDIA GeForce RTX 5090) | 384 x 384 | 1 | 1.11 | 358% | 132.63 | 7.88 | x7.1 | 6.0e-07 |
| GPU (NVIDIA GeForce RTX 5090) | 768 x 768 | 1 | 2.31 | 196% | 255.57 | 13.64 | x5.9 | 7.2e-07 |

| Device | Training step ms (4 crops of 128 x 128) | Reference ms |
|---|---|---|
| CPU, 1 thread | 128.69 | 151.99 |
| CPU, 20 threads | 65.21 | 61.05 |
| GPU (NVIDIA GeForce RTX 5090) | 16.37 | 16.34 |
