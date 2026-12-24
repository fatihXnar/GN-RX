# KolektorSDD2: GN-RX against the baselines (test, official split)

Difference = mean GN-RX - mean baseline; 95% CI: bootstrap; p: exact two-sided permutation test of the runs (SuperSimpleNet, published: exact sign-flip test of the GN-RX seeds about the published value); above / below: GN-RX seeds above every / below every baseline run.

## pixel AUPRC

| Baseline | N | Runs (GN-RX / base) | GN-RX | Baseline | Difference | 95% CI | p | min p | Seeds above / below |
|---|---|---|---|---|---|---|---|---|---|
| Božič et al. | 0 | 5 / 3 | 0.579 | 0.010 | +0.569 | [+0.519, +0.604] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 16 | 5 / 3 | 0.626 | 0.454 | +0.172 | [+0.145, +0.196] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 53 | 5 / 3 | 0.708 | 0.523 | +0.185 | [+0.167, +0.209] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 126 | 5 / 3 | 0.802 | 0.614 | +0.188 | [+0.178, +0.197] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 246 | 5 / 3 | 0.814 | 0.676 | +0.138 | [+0.119, +0.155] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 0 | 5 / 3 | 0.579 | 0.013 | +0.566 | [+0.515, +0.604] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 16 | 5 / 3 | 0.626 | 0.150 | +0.475 | [+0.384, +0.613] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 53 | 5 / 3 | 0.708 | 0.313 | +0.394 | [+0.344, +0.425] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 126 | 5 / 3 | 0.802 | 0.356 | +0.446 | [+0.421, +0.476] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 246 | 5 / 3 | 0.814 | 0.373 | +0.442 | [+0.407, +0.478] | 0.0179 | 0.0179 | 5 / 0 |
| SuperSimpleNet, retrained | 0 | 5 / 3 | 0.579 | 0.440 | +0.139 | [+0.087, +0.178] | 0.0179 | 0.0179 | 5 / 0 |
| SuperSimpleNet, retrained | 246 | 5 / 3 | 0.814 | 0.808 | +0.006 | [-0.010, +0.019] | 0.7500 | 0.0179 | 4 / 1 |
| SuperSimpleNet (published) | 0 | 5 / published | 0.579 | 0.476 | +0.103 | [+0.053, +0.138] | 0.0625 | 0.0625 | 5 / 0 |
| SuperSimpleNet (published) | 16 | 5 / published | 0.626 | 0.591 | +0.035 | [+0.008, +0.059] | 0.1250 | 0.0625 | 4 / 1 |
| SuperSimpleNet (published) | 53 | 5 / published | 0.708 | 0.680 | +0.028 | [+0.022, +0.034] | 0.0625 | 0.0625 | 5 / 0 |
| SuperSimpleNet (published) | 126 | 5 / published | 0.802 | 0.765 | +0.037 | [+0.028, +0.046] | 0.0625 | 0.0625 | 5 / 0 |
| SuperSimpleNet (published) | 246 | 5 / published | 0.814 | 0.813 | +0.001 | [-0.015, +0.015] | 0.8750 | 0.0625 | 3 / 2 |

## image AP

| Baseline | N | Runs (GN-RX / base) | GN-RX | Baseline | Difference | 95% CI | p | min p | Seeds above / below |
|---|---|---|---|---|---|---|---|---|---|
| Božič et al. | 0 | 5 / 3 | 0.919 | 0.764 | +0.156 | [+0.109, +0.203] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 16 | 5 / 3 | 0.934 | 0.874 | +0.061 | [+0.051, +0.072] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 53 | 5 / 3 | 0.941 | 0.897 | +0.044 | [+0.032, +0.057] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 126 | 5 / 3 | 0.946 | 0.919 | +0.027 | [+0.018, +0.037] | 0.0179 | 0.0179 | 5 / 0 |
| Božič et al. | 246 | 5 / 3 | 0.954 | 0.943 | +0.012 | [+0.001, +0.021] | 0.1250 | 0.0179 | 4 / 0 |
| Božič, size-matched | 0 | 5 / 3 | 0.919 | 0.285 | +0.634 | [+0.485, +0.764] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 16 | 5 / 3 | 0.934 | 0.422 | +0.513 | [+0.347, +0.818] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 53 | 5 / 3 | 0.941 | 0.704 | +0.237 | [+0.160, +0.290] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 126 | 5 / 3 | 0.946 | 0.711 | +0.236 | [+0.213, +0.267] | 0.0179 | 0.0179 | 5 / 0 |
| Božič, size-matched | 246 | 5 / 3 | 0.954 | 0.764 | +0.190 | [+0.152, +0.233] | 0.0179 | 0.0179 | 5 / 0 |
| SuperSimpleNet, retrained | 0 | 5 / 3 | 0.919 | 0.972 | -0.052 | [-0.064, -0.041] | 0.0179 | 0.0179 | 0 / 5 |
| SuperSimpleNet, retrained | 246 | 5 / 3 | 0.954 | 0.975 | -0.020 | [-0.029, -0.013] | 0.0357 | 0.0179 | 0 / 5 |
| SuperSimpleNet (published) | 0 | 5 / published | 0.919 | 0.972 | -0.053 | [-0.064, -0.042] | 0.0625 | 0.0625 | 0 / 5 |
| SuperSimpleNet (published) | 16 | 5 / published | 0.934 | 0.973 | -0.039 | [-0.045, -0.032] | 0.0625 | 0.0625 | 0 / 5 |
| SuperSimpleNet (published) | 53 | 5 / published | 0.941 | 0.977 | -0.036 | [-0.046, -0.027] | 0.0625 | 0.0625 | 0 / 5 |
| SuperSimpleNet (published) | 126 | 5 / published | 0.946 | 0.974 | -0.028 | [-0.035, -0.019] | 0.0625 | 0.0625 | 0 / 5 |
| SuperSimpleNet (published) | 246 | 5 / published | 0.954 | 0.978 | -0.024 | [-0.031, -0.017] | 0.0625 | 0.0625 | 0 / 5 |

## Summary

- pixel AUPRC, GN-RX vs Božič et al.: ahead at 5/5 N; p from 0.018 to 0.018; differences N=0: +0.569, N=16: +0.172, N=53: +0.185, N=126: +0.188, N=246: +0.138
- pixel AUPRC, GN-RX vs Božič, size-matched: ahead at 5/5 N; p from 0.018 to 0.018; differences N=0: +0.566, N=16: +0.475, N=53: +0.394, N=126: +0.446, N=246: +0.442
- pixel AUPRC, GN-RX vs SuperSimpleNet, retrained: ahead at 2/2 N; p from 0.018 to 0.750; differences N=0: +0.139, N=246: +0.006
- pixel AUPRC, GN-RX vs SuperSimpleNet (published): ahead at 5/5 N; p from 0.062 to 0.875; differences N=0: +0.103, N=16: +0.035, N=53: +0.028, N=126: +0.037, N=246: +0.001
- image AP, GN-RX vs Božič et al.: ahead at 5/5 N; p from 0.018 to 0.125; differences N=0: +0.156, N=16: +0.061, N=53: +0.044, N=126: +0.027, N=246: +0.012
- image AP, GN-RX vs Božič, size-matched: ahead at 5/5 N; p from 0.018 to 0.018; differences N=0: +0.634, N=16: +0.513, N=53: +0.237, N=126: +0.236, N=246: +0.190
- image AP, GN-RX vs SuperSimpleNet, retrained: ahead at 0/2 N; p from 0.018 to 0.036; differences N=0: -0.052, N=246: -0.020
- image AP, GN-RX vs SuperSimpleNet (published): ahead at 0/5 N; p from 0.062 to 0.062; differences N=0: -0.053, N=16: -0.039, N=53: -0.036, N=126: -0.028, N=246: -0.024

