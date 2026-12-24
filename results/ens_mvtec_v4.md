# Ensemble size M (test; mean logit map of M seeds, no blur; each model the mean of 4 flipped views)

| Group | M | Parameters | Subsets | pixel AUPRC (mean, min-max) | image AP (mean, min-max) | pixel AUROC (mean, min-max) | AUPRO (mean, min-max) | image AUROC (mean, min-max) |
|---|---|---|---|---|---|---|---|---|
| - | 1 | 19,168 | 10 | 0.638 (0.419-0.900) | 0.989 (0.958-1.000) | 0.940 (0.906-0.974) | 0.879 (0.789-0.940) | 0.969 (0.920-0.998) |
| - | 4 | 76,672 | 10 | 0.676 (0.462-0.924) | 0.993 (0.972-1.000) | 0.956 (0.922-0.983) | 0.908 (0.831-0.959) | 0.979 (0.937-1.000) |
| - | 8 | 153,344 | 10 | 0.687 (0.473-0.928) | 0.994 (0.975-1.000) | 0.961 (0.927-0.985) | 0.917 (0.844-0.965) | 0.982 (0.942-1.000) |
