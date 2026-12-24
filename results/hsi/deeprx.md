# Deep-RX (pixel VAE as its paper) on the hyperspectral scenes

300 epochs, seeds [0, 1, 2]; mean over seeds.

| Scene | Bands | AUROC | sd | AUPRC | s per seed |
|---|---|---|---|---|---|
| SanDiego/San_Diego | 189 | 0.9727 | 0.0159 | 0.535 | 27 |
| HYDICE_Urban/HYDICE-urban | 175 | 0.9430 | 0.0185 | 0.714 | 20 |
| ABU/abu-airport-1 | 205 | 0.8929 | 0.0111 | 0.173 | 24 |
| ABU/abu-airport-2 | 205 | 0.9437 | 0.0091 | 0.426 | 24 |
| ABU/abu-airport-3 | 205 | 0.9284 | 0.0101 | 0.206 | 25 |
| ABU/abu-airport-4 | 191 | 0.9515 | 0.0094 | 0.133 | 27 |
| ABU/abu-beach-1 | 188 | 0.9637 | 0.0127 | 0.190 | 60 |
| ABU/abu-beach-2 | 193 | 0.9504 | 0.0056 | 0.197 | 27 |
| ABU/abu-beach-3 | 188 | 0.9469 | 0.0318 | 0.206 | 26 |
| ABU/abu-beach-4 | 102 | 0.9169 | 0.0011 | 0.276 | 50 |
| ABU/abu-urban-1 | 204 | 0.9301 | 0.0104 | 0.064 | 24 |
| ABU/abu-urban-2 | 207 | 0.9615 | 0.0131 | 0.358 | 25 |
| ABU/abu-urban-3 | 191 | 0.9691 | 0.0104 | 0.110 | 27 |
| ABU/abu-urban-4 | 205 | 0.9646 | 0.0111 | 0.369 | 25 |
| ABU/abu-urban-5 | 205 | 0.8908 | 0.0108 | 0.115 | 25 |
| **Mean (15)** | | **0.9417** | | 0.271 | |
