<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
  <img src="assets/banner_light.svg" width="100%" alt="InfoGeo: Information-Theoretic Object-Centric Learning for Cross-View Generalizable UAV Geo-Localization">
</picture>

<p align="center">
  By <a href="https://hrt00.github.io/hyzhang.github.io/" target="_blank">Hongyang Zhang<sup>1,*</sup></a>,&nbsp;
  Maonan Wang<sup>2,3,*</sup>,&nbsp;
  Ziyao Wang<sup>1</sup>,&nbsp;
  Hongrui Yin<sup>1,2</sup>,&nbsp;
  Man On Pun<sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup>CUHK-Shenzhen; 
  <sup>2</sup>CUHK; 
  <sup>3</sup>Shanghai AI Lab
</p>

<p align="center">
  <sup>*</sup>Equal contribution. <sup>†</sup>Corresponding author.
</p>

<p>
  <a href="https://hrt00.github.io/Official_InfoGeo/"><b>🌐 Project page</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2605.07099"><b>📄 Paper</b></a> &nbsp;·&nbsp;
  <a href="https://drive.google.com/drive/folders/14cTbTPOniN_VlJrifTMdjWJ3foGgqIuq"><b>📦 Checkpoints</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>🚀 Quick start</b></a> &nbsp;·&nbsp;
  <a href="#reproduction"><b>📋 Results</b></a>
</p>
<p>
  <a href="https://arxiv.org/abs/2605.07099"><img src="https://img.shields.io/badge/arXiv-2605.07099-b31b1b" alt="arXiv 2605.07099"></a>
  <img src="https://img.shields.io/badge/ICML-2026-168bba" alt="ICML 2026">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT License"></a>
  <a href="https://drive.google.com/drive/folders/14cTbTPOniN_VlJrifTMdjWJ3foGgqIuq"><img src="https://img.shields.io/badge/Weights-Download-269886" alt="Download checkpoints"></a>
</p>

</div>

**InfoGeo** learns object-centric representations for cross-view UAV geo-localization. It aligns structural relations across views through an information bottleneck formulation, preserving view-invariant information while suppressing view-specific noise. This repository provides the training and evaluation code, experiment launchers, checkpoint links and reproduction logs.

## <a id="news"></a> 🔥 News

- 🎬 **December 13, 2026:** The [interactive project demo](https://hrt00.github.io/Official_InfoGeo/) is live: a 60-second overview, visual-concept and weather explorers, retrieval cases, and filterable paper results. Original ICML figures are preserved.
- 🚀 **July 30, 2026:** The InfoGeo model and evaluation code are now open source.
- 🚩 **June 13, 2026:** The InfoGeo model checkpoints have been released.
- 😃 **May 26, 2026:** InfoGeo was featured on [WeChat](https://mp.weixin.qq.com/s/S_7yeJJbXJIqsDUSS8Mf-w) (公众号：**Visual-Language Navigation / 视觉语言导航**).
- 🚩 **May 08, 2026:** Our [preprint](https://arxiv.org/pdf/2605.07099) is now available.
- 🎉 **May 01, 2026:** InfoGeo has been accepted to ICML'26. See you in Seoul, South Korea!

<a id="highlights"></a>
## ✨ Highlights

- **Object-centric representations.** Learn structural relations across UAV and satellite views to handle visual clutter.
- **Interactive research demos.** [Explore published visual concepts, weather comparisons and retrieval cases](https://hrt00.github.io/Official_InfoGeo/#explore), or [download the captioned overview video](https://hrt00.github.io/Official_InfoGeo/assets/infogeo-overview.mp4). These demos replay published evidence; released model evaluation uses the recipes below.
- **An information bottleneck perspective.** Preserve view-invariant information while suppressing view-specific noise.
- **Ready-to-run experiment recipes.** Shared training and evaluation entry points with DenseUAV, University-1652 and GTA-UAV launchers.
- **Traceable reproduction results.** Released checkpoint evaluation logs report **89.85%** and **92.73%** R@1 for transfer from DenseUAV and University-1652 to SUES-200 at 150 m.

<details>
<summary><b>Contents</b></summary>

- [News](#news) · [Highlights](#highlights)
- [Models and results](#models)
- [How it works](#overview)
- [Quick start](#quick-start) · [Datasets](#datasets)
- [Training](#training) · [Evaluation](#evaluation)
- [Reproduction logs](#reproduction)
- [Repository layout](#layout) · [Citation](#citation)

</details>

<a id="models"></a>
## 📊 Models and results

[Download InfoGeo checkpoints](https://drive.google.com/drive/folders/14cTbTPOniN_VlJrifTMdjWJ3foGgqIuq). Select the checkpoint that matches the training dataset and evaluation protocol.

| Training dataset | Evaluation | R@1 (%) | AP (%) | Recipe | Record |
| --- | --- | ---: | ---: | --- | --- |
| DenseUAV | SUES-200 · 150 m | **89.8500** | 91.6127 | [Launcher](scripts/dense_to_sues150.sh) | [Epoch 1](results/dense_to_sues150/eval.log) |
| University-1652 | SUES-200 · 150 m | **92.7250** | 93.9302 | [Launcher](scripts/university_to_sues150.sh) | [Epoch 28](results/university_to_sues150/eval.log) |
| GTA-UAV | GTA-UAV · cross-area | — | — | [Launcher](scripts/gta_cross_area.sh) | Not included in released logs |

SUES-200 results use drone-to-satellite retrieval with **4,000 queries**, **200 gallery images** and evaluation batch size **128**. See [reproduction logs](#reproduction) for recorded environments. A dash means that this repository does not include a corresponding evaluation record.

<a id="overview"></a>
## 📝 Overview

<div align="center">
  <img src="assets/overview.png" width="850" alt="InfoGeo framework overview"/>
  <br>
  <em>Overview of the InfoGeo framework.</em>
</div>

Cross-view geo-localization (CVGL) matches ground or UAV imagery with satellite views to support localization and navigation in GPS-denied environments. Changes in regional appearance and weather create domain shifts that challenge global feature alignment. UAV imagery adds another difficulty: its broad field of view captures dense, fine-grained objects that introduce visual clutter.

**InfoGeo** draws on Object-Centric Learning (OCL) to improve robustness and generalization. It formulates learning as an information bottleneck with two objectives:

- **Preserve view-invariant information** by aligning object-centric structural relations across views.
- **Suppress view-specific noise** through cross-view knowledge constraints.

<a id="how-to-use"></a>
<a id="quick-start"></a>
## 🚀 Quick start

### Environment

Clone the repository and create a Python 3.10 environment. Run the following commands from the repository root after cloning.

```bash
git clone https://github.com/HRT00/Official_InfoGeo.git
cd Official_InfoGeo
conda create -n cvgl python=3.10 -y
conda activate cvgl
python -m pip install --upgrade pip
pip install -r requirements.txt
unzip -q dinov2-main.zip -d vendor
```

These shell commands target Linux or WSL with Bash. On Windows, use WSL for the launchers.

The requirements pin PyTorch 2.0.1 with CUDA 11.8. Training uses a single CUDA GPU, selected through `CUDA_VISIBLE_DEVICES`.

<a id="datasets"></a>
### Datasets

Prepare the images following the instructions from each dataset repository.

| Dataset | Resource |
| --- | --- |
| University-1652 | [Dataset and baseline](https://github.com/layumi/University1652-Baseline) |
| SUES-200 | [Dataset and benchmark](https://github.com/Reza-Zhu/SUES-200-Benchmark) |
| DenseUAV | [Dataset repository](https://github.com/Dmmm1997/DenseUAV) |
| GTA-UAV (GTA-V) | [Dataset repository](https://github.com/Yux1angJi/GTA-UAV) |

Set `DATA_ROOT` to the parent directory of the datasets. The default is `data/` under the repository root.

```bash
export DATA_ROOT=/path/to/datasets
```

<details>
<summary>Expected dataset layout</summary>

```text
$DATA_ROOT/
├── DenseUAV/
│   └── train/
│       ├── drone/<location_id>/H80.JPG
│       └── satellite/<location_id>/...
├── University-1652/
│   └── train/
│       ├── drone/<location_id>/image-41.jpeg ... image-49.jpeg
│       └── satellite/<location_id>/...
├── SUES-200/
│   └── SUES-200-512x512/Testing/150/
│       ├── query_drone/<location_id>/...
│       └── gallery_satellite/<location_id>/...
└── GTA-UAV/
    ├── cross-area-drone2sate-train.json
    ├── cross-area-drone2sate-test.json
    ├── satellite/...
    └── ... image paths referenced by the metadata
```

</details>

For experiments with weather variations, prepare the query images using WeatherPrompt and its weather generation script. [WeatherPrompt](https://github.com/Jahawn-Wen/WeatherPrompt) · [Generation script](https://github.com/Jahawn-Wen/WeatherPrompt/blob/main/weather.py)

### Model checkpoints

| Component | Download |
| --- | --- |
| DINOv2-base backbone | [DINOv2 repository](https://github.com/facebookresearch/dinov2) |
| InfoGeo model checkpoints | [Google Drive](https://drive.google.com/drive/folders/14cTbTPOniN_VlJrifTMdjWJ3foGgqIuq) |

For training, place the pretrained DINOv2-base weights at `checkpoints/dinov2_vitb14_pretrain.pth`, or specify their location through `DINOV2_WEIGHTS`.

```bash
export DINOV2_WEIGHTS=/path/to/dinov2_vitb14_pretrain.pth
```

Evaluation loads the full InfoGeo checkpoint supplied with `--checkpoint`.

<a id="training"></a>
## 🏋️ Training

All experiments use `train_reference.py` for training. Each bash script provides the configuration for its training dataset and evaluation protocol. After preparing the datasets and pretrained backbone, run the corresponding command below.

```bash
# DenseUAV to SUES-200 at 150 m
CUDA_VISIBLE_DEVICES=0 bash scripts/dense_to_sues150.sh train

# University-1652 to SUES-200 at 150 m
CUDA_VISIBLE_DEVICES=0 bash scripts/university_to_sues150.sh train

# GTA-UAV cross-area retrieval
CUDA_VISIBLE_DEVICES=0 bash scripts/gta_cross_area.sh train
```

<a id="evaluation"></a>
## 📏 Evaluation

Use the matching launcher in `eval` mode to run `eval_cvgl_slot.py`. Pass the full checkpoint path from a completed run or a downloaded InfoGeo checkpoint. [Evaluation script](eval_cvgl_slot.py)

```bash
# DenseUAV-trained checkpoint → SUES-200 at 150 m
CUDA_VISIBLE_DEVICES=0 bash scripts/dense_to_sues150.sh eval \
  --checkpoint /path/to/dense_checkpoint.pth

# University-trained checkpoint → SUES-200 at 150 m
CUDA_VISIBLE_DEVICES=0 bash scripts/university_to_sues150.sh eval \
  --checkpoint /path/to/university_checkpoint.pth

# GTA-UAV cross-area checkpoint → GTA-UAV cross-area test split
CUDA_VISIBLE_DEVICES=0 bash scripts/gta_cross_area.sh eval \
  --checkpoint /path/to/gta_checkpoint.pth
```

Both SUES-200 launchers use `Testing/150` with **4,000 drone queries and 200 satellite gallery images**. For comparison with the recorded results below, use the indicated checkpoint epoch and evaluation batch size of 128.

<a id="rerun-11-26"></a>
<a id="reproduction"></a>
<a id="reprodurce"></a>
## 📋 Reproduction logs

We include the training logs and separate checkpoint evaluation records from **`rerun_11_26`** in `results/`. These records cover DenseUAV and University-1652 transfer to SUES-200 at 150 m (see [Result logs](results/)).

| Training dataset | Checkpoint epoch | R@1 (%) | AP (%) | Training log | Evaluation log |
| --- | ---: | ---: | ---: | --- | --- |
| DenseUAV | 1 | 89.8500 | 91.6127 | [train.log](results/dense_to_sues150/train.log) | [eval.log](results/dense_to_sues150/eval.log) |
| University-1652 | 28 | 92.7250 | 93.9302 | [train.log](results/university_to_sues150/train.log) | [eval.log](results/university_to_sues150/eval.log) |

The logs record different environments: **DenseUAV: PyTorch 2.6.0+cu124**; **University-1652: PyTorch 2.0.1+cu118**. The pinned requirements match the latter. These are checkpoint evaluation records from the repository, not a new benchmark run.

<a id="layout"></a>
## 🗂️ Repository layout

| Path | Contents |
| --- | --- |
| `train_reference.py` | Shared training entry point |
| `eval_cvgl_slot.py` | Checkpoint evaluation for SUES-200 and GTA-UAV |
| `scripts/` | Three experiment launchers, each supporting train and eval |
| `cvgl_base/` | Backbones, datasets, retrieval models, losses and evaluators |
| `slot_attention/` | Object-centric slot attention modules |
| `results/` | Released training and checkpoint evaluation logs |
| `assets/` | Framework figure and light/dark README banners |
| `docs/` | Standalone project page and GitHub Pages setup instructions |
| `dinov2-main.zip` | Repository-local DINOv2 source; extract into vendor/ |

## 🙏 Acknowledgements

We thank the open-source community and the researchers working on Object-Centric Learning and Cross-View Geo-Localization. Our implementation builds on [DIAS](https://github.com/Genera1Z/DIAS) and [CVCities](https://github.com/GaoShuang98/CVCities).

<a id="citation"></a>
## Citation

If you use InfoGeo in your research, please consider citing our work:

```bibtex
@InProceedings{pmlr-v306-zhang26gg,
  title = 	 {{I}nfo{G}eo: Information-Theoretic Object-Centric Learning for Cross-View Generalizable {UAV} Geo-Localization},
  author =       {Zhang, Hongyang and Wang, Maonan and Wang, Ziyao and Yin, Hongrui and Pun, Man On},
  booktitle = 	 {Proceedings of the 43rd International Conference on Machine Learning},
  pages = 	 {159097--159121},
  year = 	 {2026},
  volume = 	 {306},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {06--11 Jul},
  publisher =    {PMLR}
}

```

## Contact

For questions about this project, please contact [hongyangzhang1@link.cuhk.edu.cn](mailto:hongyangzhang1@link.cuhk.edu.cn).
