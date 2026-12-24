# Results of a full rerun

The result files of one complete run of `reproduce_32gb` from scratch (RTX 5090, December 2026): the final models, the ablations and
the baselines were trained again. They are **not the runs behind the numbers of the paper**. The paper reports the original runs, and this rerun
shows how closely they are reproduced. GPU kernels of PyTorch are not deterministic, so the values differ slightly.

| Test result | | Paper | This rerun |
|---|---|---|---|
| KolektorSDD2, pixel AUPRC, 0 / 16 / 53 / 126 / 246 masks | GN-RX | 0.589 / 0.620 / 0.704 / 0.776 / 0.815 | 0.579 / 0.626 / 0.708 / 0.802 / 0.814 |
| | Božič et al., retrained | 0.010 / 0.452 / 0.530 / 0.623 / 0.675 | 0.010 / 0.454 / 0.523 / 0.614 / 0.676 |
| | SuperSimpleNet, retrained, 0 / 246 masks | 0.475 / 0.807 | 0.440 / 0.808 |
| KolektorSDD, pixel AUPRC, 0 / 5 / 10 / 15 / 20 / 33 masked commutators | GN-RX | 0.500 / 0.750 / 0.789 / 0.806 / 0.815 / 0.823 | 0.505 / 0.746 / 0.789 / 0.797 / 0.809 / 0.825 |
| MVTec AD textures, pixel AUPRC, no labels, ten seeds | GN-RX, one model / four / eight | 0.615 / 0.674 / 0.690 | 0.614 / 0.672 / 0.686 |
| | EfficientAD-S | 0.652 | 0.654 |
| MVTec AD, pixel false-alarm rate over its target, 10⁻³ / 10⁻⁴ | GN-RX | 1.6 / 1.6 | 1.8 / 1.6 |
| 15 hyperspectral scenes, mean AUROC, untrained | RX / robust RX (GN-RX) / RRX | 0.959 / 0.964 / 0.971 | 0.959 / 0.964 / 0.971 |

Every main result of GN-RX lies within the spread over its seeds. The largest difference is SuperSimpleNet without masks (0.440
against 0.475), in favor of GN-RX; the paper keeps the higher value. On KolektorSDD the paper uses five seeds per fold and the
rerun ten.

## Files

One folder or file per job of `scripts/reproduce.py`; the table "Where each result comes from" in the main
[README](../README.md) gives the table or figure of the paper. `.json`: all values, per seed (`results_s<seed>.json`), per scene or per subset of
seeds; `.md`: the same as a readable table.

| Path | Content |
|---|---|
| `gnrx/` | GN-RX on KolektorSDD2, KolektorSDD and MVTec AD |
| `ens_*`, `ksdd2_stats`, `ksdd_stats` | ensembles, flipped views (`v4`), statistical tests |
| `bozic_*`, `ssn_ksdd2_eval.json`, `ssn/`, `pw_*` | baselines with labels |
| `*_zero/`, `heldout_zero`, `effad_*`, `draem_*` | baselines without labels |
| `ablations/` | validation images, three seeds |
| `cfar_*`, `operating_points` | binary masks and operating points |
| `hsi/` | hyperspectral scenes |
| `cost_*` | parameters, operations and times; the CPU times here are from an Intel CPU, those of Table 4 from a Ryzen 9 7950X |

Weights, score maps and logs are left out because of their size.
