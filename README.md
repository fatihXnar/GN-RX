# GN-RX: Global Neural RX

Code of the paper *Global Neural RX: Lightweight Anomaly Detection Without Pretrained Backbones* by Fatih Nar, Baha Şen
and Atilla Özgür (submitted to IEEE Access).

GN-RX marks the anomalous pixels of an image with one global RX detector on the input values joined with the features of a
small encoder. The background is estimated from the image itself, robustly (10% trimmed, then one EM step). The model has
19,168 parameters for RGB, needs no pretrained backbone, accepts any number of channels, and trains with no, few, or
full pixel labels. Untrained, it is RX with a robust background.

![Architecture of GN-RX](figures/architecture.png)

*Fig. 1 of the paper: the encoder adds features to the input, and one RX scores both against the background of the image
itself, estimated in three passes. Dashed: training only.*

| Folder | Content |
|---|---|
| `scripts/` | the model (`train_gnrx.py`), the baselines, the evaluation, and `reproduce.py`, which holds every experiment |
| `gnrx/` | shared parts: RX, metrics, thresholds, packed training |
| `tests/` | the tests (`python -m pytest`) |
| `reproduce_*.bat`, `reproduce_*.sh` | one command for all experiments of the paper, by GPU memory, for Windows and Linux |
| [`results/`](results/) | the result files of a full rerun from scratch, next to the numbers of the paper |
| [`presentation/`](presentation/) | an explainer video of 7 minutes with AI-generated narration ([watch it in the browser](https://fatihxnar.github.io/GN-RX/presentation/Global%20Neural%20RX.mp4)), a one-page summary ([Infographic](https://fatihxnar.github.io/GN-RX/presentation/Infographic.html)), and a step-by-step tutorial of the paper with every derivation ([PDF, 116 slides](https://fatihxnar.github.io/GN-RX/presentation/Paper%20presentation.pdf)) |

## Results in brief

| KolektorSDD2, test pixel AUPRC | 0 masks | 16 | 53 | 126 | 246 |
|---|---|---|---|---|---|
| GN-RX (19k parameters) | 0.589 | 0.620 | 0.704 | 0.776 | 0.815 |
| GN-RX ×4 (ensemble of four, 77k) | 0.646 | 0.661 | 0.760 | 0.834 | 0.855 |
| Božič et al., retrained (15.6M) | 0.010 | 0.452 | 0.530 | 0.623 | 0.675 |
| SuperSimpleNet, retrained (33.7M, ImageNet backbone) | 0.475 | – | – | – | 0.807 |

GN-RX does not lead in ranking whole images as defective or normal: there, detectors with a pretrained backbone are ahead.

<img src="figures/score_maps.png" width="380" alt="Score maps of GN-RX on four KolektorSDD2 test images">

*Fig. 4 of the paper: KolektorSDD2 test images chosen by a fixed rule, with image labels only (N = 0) and with all masks
(N = 246). The outline is the true defect.*

## Installation

Python 3.10 or newer, an NVIDIA GPU for training (inference also runs on a CPU). Tested with Python 3.13 and 3.14, PyTorch
2.14 and 2.15 with CUDA 13.2, on Windows.

```
git clone https://github.com/fatihXnar/GN-RX GN-RX/Code
cd GN-RX/Code
python -m pip install torch torchvision      # the build for your CUDA version: https://pytorch.org
python -m pip install -e .[test]
python -m pytest                             # optional, about 10 minutes on a CPU
```

The scripts read `../Data` beside this folder, so clone into a folder of its own, as above.

## Use it on an image

The untrained model needs no data. `x` is a batch of standardized images with any number of channels; larger logits are more
anomalous.

```python
import sys
sys.path[:0] = ["scripts", "."]
import torch
import train_gnrx as G

args = G.finish_args(G.build_parser(sets_required=False).parse_args(["--final", "--refine", "headg"]))
net = G.build(3, args, seed=0).eval()        # 3 channels, untrained: RX with a robust background
x = torch.randn(1, 3, 256, 256)
with torch.no_grad():
    logit = net(x).view(256, 256)
```

`net.n_parameters()` gives the 19,168 parameters of the paper; `net.parameters()` holds one more scalar, `m.b`, left from an
earlier model, fixed at zero and unused.

Trained models (`train_gnrx.py --save-weights`): `G.load_weights(path)`, or `G.load_ensemble([path0, path1, path2, path3])`
for GN-RX ×4. All options of the training are at the top of `scripts/train_gnrx.py`.

## Data

Download the data sets yourself and accept their licenses (KolektorSDD2, KolektorSDD and MVTec AD are for non-commercial
use). Expected folders:

| Folder | Content | Source |
|---|---|---|
| `../Data/Real/KolektorSDD2` | `train/`, `test/`, `split_weakly_<N>.pyb` | https://www.vicos.si/resources/kolektorsdd2/ ; if your download lacks the `.pyb` files, the setup below adds them |
| `../Data/Real/KolektorSDD` | `kos01/` ... `kos50/` | https://www.vicos.si/resources/kolektorsdd/ , the version with **fine annotations** |
| `../Data/Real/MVTecAD` | `carpet/`, `grid/`, `leather/`, `tile/`, `wood/` | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| `../Data/Real/ABU` | 13 scenes `abu-*.mat` | https://github.com/sxt1996/Airport-Beach-Urban-ABU |
| `../Data/Real/SanDiego` | `San_Diego.mat` | https://github.com/yousefan/CNND |
| `../Data/Real/HYDICE_Urban` | `HYDICE-urban.mat` | https://github.com/sxt1996/HYDICE |

The texture data set DTD, the ImageNet weights and the EfficientAD-S teacher are downloaded by the first job.

## Reproduce the paper

```
python scripts/setup_competitors.py          # once: code and environments of Božič et al. and SuperSimpleNet (needs git)
reproduce_32gb --check                       # packages, GPU, data, competitor code, disk (Linux: ./reproduce_32gb.sh)
reproduce_32gb --smoke                       # a short rehearsal of every kind of job; its numbers mean nothing
reproduce_32gb                               # everything
```

`scripts/reproduce.py` holds every experiment as one list of jobs. `--estimate` prints the hours per stage, `--list` every
command, `--stages gnrx eval` runs a part, `--only "ksdd2_*"` selected jobs.

| Wrapper (`.bat` Windows, `.sh` Linux) | GPU | Estimated time | Left out (GPU memory) |
|---|---|---|---|
| `reproduce_8gb` | 8 GB | 9.4 days | GN-RX on KolektorSDD, DRAEM |
| `reproduce_8gb --practical` | 8 GB | GN-RX only, see `--estimate` | the other methods |
| `reproduce_12gb` | 12 GB | 6.7 days | GN-RX on KolektorSDD |
| `reproduce_32gb` | 32 GB | 4.6 days | – |
| `reproduce_h100` | 80 GB | 3.2 days (not measured) | – |

**If the run stops** (power failure, restart, Ctrl+C, closed terminal), give the same command again: finished jobs and models
are skipped. The runner also blocks the automatic sleep, allows one run per output folder, computes files again that a
power failure cut off, retries a failed job once, stops one that hangs, and holds back an evaluation until all its models
are there. Watch `runs/repro_<profile>/run.log` and `summary.txt`; `logs/` has one log per job.

It cannot stop the automatic updates of Windows, which restart the machine: pause them. On a laptop keep the lid open and the
charger connected; over SSH use `tmux` or `nohup`. A full run needs about 90 GB of disk.

GPU kernels of PyTorch are not deterministic, so a rerun differs slightly. Two full reruns from scratch (12 GB: without GN-RX
on KolektorSDD) gave every main result of GN-RX within the spread over its seeds; the files of the 32 GB rerun are in
[`results/`](results/). The estimate for 8 GB scales the
measured times.

## Where each result comes from

Job names of `reproduce.py`; results in `runs/repro_<profile>`.

| Paper | Jobs |
|---|---|
| Table 3, Fig. 3 (KolektorSDD2, KolektorSDD) | `ksdd2_N*`, `ksdd_fold*`, `bozic_*`, `ssn_*`, `pw_*`, `zero_*`, `effad_*`; statistics `stats_ksdd2`, `stats_ksdd` |
| Table 4, Section V-E (cost) | `gnrx_cost`, `time_ksdd2`, `time_ksdd2_cpu`, `time_baselines` (on an idle machine) |
| Table 5 (ensembles, flipped views) | `ens_*`; its time row: `scripts/ensemble_time.py` |
| Table 6 (RX ladder) | hyperspectral: `kernel_rx`; images: `scripts/train_gnrx.py --final --steps 0 --rx plain` or `em`, `--rff-map 0 / 27 / 256` |
| Table 7, Section V-C (ablations) | `refine_on_*`, `refine_off_*`, `nohead_*`, `nohead_noem_*`, `three_scales_*`, `context_off_*`, `noem_*` |
| Table 8 (binary masks) | `cfar_mvtec`, `cfar_ksdd2`, `cfar_hsi` |
| Table 9 (MVTec AD) | `mvtec_a`, `ens_mvtec_*`, `zero_mvtec`, `effad_mvtec_*`, `draem_*` |
| Table 10 (hyperspectral scenes) | `gnrx_untrained`, `trim_fence`, `kernel_rx`, `deeprx`, `pretrained`, `effad` |
| Operating points, Fig. 4 | `operating_points`, `maps`, `fig_maps` |
| Section VI-C (heavy-tailed background) | `scripts/gauss_check.py` |
| Validation studies in the text | `--with-screens` |

`fig_labels.py` (Fig. 3) and `fig_size.py` (Fig. 5) draw the numbers of the paper, which they contain, not those of a rerun. Fig. 2:
`scripts/make_data_figure.py`.

## Protocol

Every setting was chosen on validation data (KolektorSDD2: a fifth of the training images; MVTec AD: half of the test images;
one exception, the input map on the hyperspectral scenes, is disclosed in the paper). Each final model reads its test split
once; second readings (ensembles, flipped views, binary masks) are marked in the paper.

## Names in the code

`scripts/train_gnrx.py` is the model of the paper. `scripts/train_gnrx_base.py` holds its base network (encoder and
projections) and comes from an earlier model, the conditional neural RX (CN-RX), as do `train_gnrx_g.py` and
`train_gnrx_ae.py`; the training code still uses parts of them.

## License and citation

The code is under the [MIT License](LICENSE). It does not contain the code of the compared methods:
`setup_competitors.py` downloads it, and it keeps its own licenses (Božič et al.: CC BY-NC-SA 4.0, non-commercial).

The MIT License covers the code only. The figures and the presentation files contain images of KolektorSDD2, whose license
allows non-commercial use only.

If you use this code, please cite the paper:

```bibtex
@misc{nar2026gnrx,
  author = {Nar, Fatih and {\c{S}}en, Baha and {\"O}zg{\"u}r, Atilla},
  title  = {Global Neural {RX}: Lightweight Anomaly Detection Without Pretrained Backbones},
  year   = {2026},
  note   = {Submitted to IEEE Access},
  url    = {https://github.com/fatihXnar/GN-RX}
}
```
