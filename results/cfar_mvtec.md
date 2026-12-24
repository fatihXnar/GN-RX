# Empirical CFAR on the MVTec AD textures (held-out half)

Thresholds from defect-free calibration images unseen by each model; the same rule for every detector. Rows: mean over seeds, then over targets. FAR = false-alarm share (target alpha).

| Detector | target alpha | AUPRC (check) | pixel FAR | pixel FAR, defect-free images | recall | precision | F1 | IoU | image FAR | image detection |
|---|---|---|---|---|---|---|---|---|---|---|
| GN-RX | 0.001 | 0.614 | 4.84e-03 | 1.83e-03 | 0.523 | 0.689 | 0.552 | 0.395 | 0.148 | 0.919 |
| GN-RX | 0.0001 | 0.614 | 1.07e-03 | 1.63e-04 | 0.328 | 0.831 | 0.443 | 0.291 | 0.091 | 0.902 |
| PaDiM | 0.001 | 0.425 | 3.89e-02 | 3.62e-03 | 0.655 | 0.310 | 0.367 | 0.232 | 0.182 | 0.868 |
| PaDiM | 0.0001 | 0.425 | 1.99e-02 | 4.77e-04 | 0.519 | 0.379 | 0.351 | 0.227 | 0.097 | 0.849 |
| PatchCore | 0.001 | 0.485 | 1.26e-01 | 1.51e-02 | 0.905 | 0.184 | 0.290 | 0.178 | 0.331 | 0.962 |
| PatchCore | 0.0001 | 0.485 | 1.00e-01 | 5.84e-03 | 0.871 | 0.214 | 0.325 | 0.205 | 0.264 | 0.970 |
| EfficientAD-S | 0.001 | 0.654 | 1.12e-01 | 1.05e-01 | 0.911 | 0.255 | 0.335 | 0.235 | 0.422 | 1.000 |
| EfficientAD-S | 0.0001 | 0.654 | 5.36e-02 | 3.40e-02 | 0.843 | 0.345 | 0.414 | 0.288 | 0.415 | 0.999 |

Image decisions: largest 8-connected region of the mask > the area that a share 0.05 of the calibration images exceeds (target image FAR = beta).
