# CPU time per KolektorSDD2 image, batch 1, float32 (Intel64 Family 6 Model 198 Stepping 2, GenuineIntel, 20 logical cores, torch 2.15.0+cu132)

| Model | Input | Parameters | GFLOP | ms per image, 1 threads | ms per image, 20 threads |
|---|---|---|---|---|---|
| GN-RX | 1 x 4 x 672 x 248 | 19,168 | 1.76 | 171.5 | 53.4 |
| Bozic et al. | 1 x 3 x 640 x 232 | 15,638,813 | 95.98 | 1310.7 | 125.3 |
| SuperSimpleNet | 1 x 3 x 640 x 232 | 33,719,363 | 219.66 | 2491.0 | 253.4 |
