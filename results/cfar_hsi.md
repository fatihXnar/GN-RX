# Analytic CFAR (chi-square) on the 15 hyperspectral scenes

Threshold u > chi2.isf(alpha, dof) / D, no calibration data; achieved false-alarm share on the background pixels and detection share of the anomalous pixels, mean over the scenes (median FAR in brackets).

| Detector | target alpha | achieved FAR (mean) | achieved FAR (median) | detection | AUPRC (check) |
|---|---|---|---|---|---|
| RX | 0.001 | 1.17e-03 | 6.05e-04 | 0.140 | 0.360 |
| RX | 0.0001 | 9.62e-04 | 5.04e-04 | 0.136 | 0.360 |
| GN-RX untrained | 0.001 | 2.49e-02 | 1.77e-02 | 0.518 | 0.356 |
| GN-RX untrained | 0.0001 | 2.38e-02 | 1.76e-02 | 0.499 | 0.356 |
| GN-RX untrained, m = 2c | 0.001 | 5.24e-02 | 5.14e-02 | 0.819 | 0.378 |
| GN-RX untrained, m = 2c | 0.0001 | 5.10e-02 | 4.99e-02 | 0.811 | 0.378 |
