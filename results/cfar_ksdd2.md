# Empirical CFAR on KolektorSDD2 (development-split models, official test split)

Thresholds from defect-free calibration images unseen by each model; the same rule for every detector. Rows: mean over seeds, then over targets. FAR = false-alarm share (target alpha).

| Detector | target alpha | AUPRC (check) | pixel FAR | pixel FAR, defect-free images | recall | precision | F1 | IoU | image FAR | image detection |
|---|---|---|---|---|---|---|---|---|---|---|
| GN-RX, N = 0 | 0.001 | 0.575 | 2.71e-03 | 1.07e-03 | 0.611 | 0.464 | 0.521 | 0.356 | 0.077 | 0.898 |
| GN-RX, N = 0 | 0.0001 | 0.575 | 7.32e-04 | 1.88e-04 | 0.513 | 0.708 | 0.593 | 0.422 | 0.076 | 0.907 |
| GN-RX, N = 53 | 0.001 | 0.710 | 2.67e-03 | 9.93e-04 | 0.762 | 0.498 | 0.598 | 0.428 | 0.058 | 0.883 |
| GN-RX, N = 53 | 0.0001 | 0.710 | 8.59e-04 | 1.61e-04 | 0.646 | 0.729 | 0.678 | 0.513 | 0.071 | 0.930 |
| GN-RX, N = 246 | 0.001 | 0.809 | 3.04e-03 | 1.03e-03 | 0.879 | 0.497 | 0.633 | 0.464 | 0.051 | 0.903 |
| GN-RX, N = 246 | 0.0001 | 0.809 | 9.38e-04 | 1.82e-04 | 0.765 | 0.737 | 0.748 | 0.597 | 0.070 | 0.950 |

Image decisions: largest 8-connected region of the mask > the area that a share 0.05 of the calibration images exceeds (target image FAR = beta).
