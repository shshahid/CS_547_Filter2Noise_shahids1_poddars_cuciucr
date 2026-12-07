[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/13bIhK2inxzjLfUUoLoltnAodFKb_YzXb?usp=sharing) [![DOI](https://img.shields.io/badge/DOI-10.1117%2F1.JMI.13.2.024004-blue.svg)](https://doi.org/10.1117/1.JMI.13.2.024004) [![arXiv](https://img.shields.io/badge/arXiv-2504.13519-b31b1b.svg)](https://arxiv.org/abs/2504.13519)
[![Hugging Face Paper](https://img.shields.io/badge/🤗%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2504.13519)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/sypsyp97/Filter2Noise)

# Filter2Noise: A Framework for Interpretable and Zero-Shot Low-Dose CT Image Denoising

**Published in the Journal of Medical Imaging, 13(2):024004, 2026.**  
[Paper](https://doi.org/10.1117/1.JMI.13.2.024004) · [arXiv](https://arxiv.org/abs/2504.13519)

## CS 547 Final Project Fork

This repository is a fork of the original Filter2Noise repository and was modified for the CS 547 Computer Vision & Image Processing final research project at SUNY Polytechnic Institute.

### Team Members

- Shreyasee Poddar
- Roman Cuciuc
- Shazman Shahid

### Class Project Modifications

Our project evaluates the original Filter2Noise method, tests on a new dataset, and adds two extensions to the sigma-map processing used by the Attention-Guided Bilateral Filter (AGBF).

#### 1. Smooth Sigma Maps

The original Filter2Noise implementation expands patch-level sigma values using nearest-neighbor interpolation. This can create abrupt block boundaries in the predicted sigma maps.

The Smooth Sigma Maps extension adds bilinear interpolation so the predicted sigma values vary more smoothly across neighboring patches.

#### 2. Edge-Aware Smooth Sigma Maps

The Edge-Aware Smooth Sigma Maps extension adds an image-gradient-based gate to the smoothing process.

In relatively flat image regions, stronger sigma-map smoothing is allowed. Near strong image edges, smoothing is reduced so the method can better preserve local anatomical boundaries.

The extension keeps the original Filter2Noise behavior available when sigma smoothing is disabled.

#### 3. Dataset Experiments
The Dataset Experiment simply tests the original Filter2Noise code on a new dataset (found here: https://www.kaggle.com/datasets/kmader/siim-medical-images/data). The dataset must be downloaded, and the "dicom_dir" folder placed in the MAIN directory. Then the code can simply be run. 

The code reads in the .dcm images, then adds artificial noise to the CT images. It then runs the default Filter2Noise denoising pipeline. For each image, it runs 4 different intensities of noise.

The epochs, seed, and image output can be adjusted (how many images to run on, and how many images to save). It saves the output images as well as 2 CSVs: one for per image metrics, and one for per noise level summary metrics.

### Environment Setup

Install the required packages with:

```bash
pip install -r requirements.txt
```

The final experiments were run using:

- Python 3.13.15
- PyTorch 2.14.0+cpu
- CPU execution
- 4 threads

### Tests

Run the original Smooth Sigma Maps tests:

```bash
python test_smooth_sigmas.py
```

Run the Edge-Aware Smooth Sigma Maps tests:

```bash
python test_edge_aware_sigmas.py
```

Run the Dataset Experiments:

```bash
python filter2noise_dataset_experiments.py
```

### Run the Class Experiments

The comparison script evaluates:

1. Original Filter2Noise
2. Filter2Noise + Smooth Sigma Maps
3. Filter2Noise + Edge-Aware Smooth Sigma Maps
4. Original Filter2Noise with new dataset

Run the final 500-epoch experiment with:

```bash
python compare_smooth_sigmas.py train --epochs 500 --strength 1 --edge-sensitivity 12 --output edge_aware_results --no-show
```

Reload and evaluate the saved checkpoints with:

```bash
python compare_smooth_sigmas.py demo --output edge_aware_results --no-show
```

The final experiment uses the same input CT pair and settings for all three methods to provide a fair comparison.

### Final Experiment Results

| Method | PSNR (dB) | SSIM | MSE |
|---|---:|---:|---:|
| Original Filter2Noise | 38.795672 | 0.90701793 | 0.0001319571 |
| Smooth Sigma Maps | 38.796730 | 0.90703448 | 0.0001319250 |
| Edge-Aware Smooth Sigma Maps | 38.796084 | 0.90702139 | 0.0001319446 |

Smooth Sigma Maps produced the best overall PSNR and SSIM in this experiment.

Edge-Aware Smooth Sigma Maps performed slightly better than the original Filter2Noise while also reducing discontinuities in the sigma maps. Its purpose is to reduce smoothing near strong image edges while still smoothing homogeneous regions.

Final metrics and comparison figures are available in:

```text
docs/edge_aware_results/
```

Additional project documentation is available in the `docs` directory.

### Dataset

One external dataset was used for the class-project extensions to test the robustness of the original Filter2Noise code (found here: https://www.kaggle.com/datasets/kmader/siim-medical-images/data). However, the other 2 experiments only use the CT data already provided with the Filter2Noise repository.


<!-- Optional: Add a Table of Contents here if desired -->

## Table of Contents

- [Abstract](#abstract)
- [News](#news)
- [Method Overview](#method-overview)
- [Key Features](#key-features)
- [Installation](#installation)
- [Usage](#usage)
- [Important Parameters](#important-parameters)
- [Citation](#citation)
- [License](#license)

## Abstract

>Noise in low-dose computed tomography (LDCT) can obscure important diagnostic details. While deep learning offers powerful denoising, supervised methods require impractical paired data, and self-supervised alternatives often use opaque, parameter-heavy networks that limit clinical trust. We propose Filter2Noise (F2N), a novel self-supervised framework for interpretable, zero-shot denoising from a single LDCT image. Instead of a black-box network, its core is an Attention-Guided Bilateral Filter, a transparent, content-aware mathematical operator. A lightweight attention module predicts spatially varying filter parameters, making the process transparent and allowing interactive radiologist control. To learn from a single image with correlated noise, we introduce a multi-scale self-supervised loss coupled with Euclidean Local Shuffle (ELS) to disrupt noise patterns while preserving anatomical integrity. On the Mayo Clinic LDCT Challenge, F2N achieves state-of-the-art results, outperforming competing zero-shot methods by up to 3.68 dB in PSNR. It accomplishes this with only 3.6k parameters, orders of magnitude fewer than competing models, which accelerates inference and simplifies deployment. By combining high performance with transparency, user control, and high parameter efficiency, F2N offers a trustworthy solution for LDCT enhancement. We further demonstrate its applicability by validating it on clinical photon-counting CT data.
## News

📢 **2026-04**: Filter2Noise is now formally published in the *Journal of Medical Imaging*.
[Paper](https://doi.org/10.1117/1.JMI.13.2.024004)

📢 **2026-03**: We have added the code for our motion-aware extension of Filter2Noise for 4D CT denoising, featuring a Deformable Attention-Guided Joint Bilateral Filter (DA-JBF) with a self-supervised training strategy. See [`motion_aware_DAJBF/`](motion_aware_DAJBF/) for details.

📢 **2026-03**: We have added an xLSTM-based variant of Filter2Noise based on the official xLSTM implementation.

- **New experimental implementation**: See `filter2noise_xlstm.py` for the xLSTM-based sigma predictor
- **Fair comparison setting**: The xLSTM variant is configured to match the same overall Filter2Noise pipeline and training protocol used by the attention and Mamba versions
- **Current conclusion**: In our preliminary tests, the xLSTM variant still underperforms the original lightweight attention-based predictor in both denoising quality and sigma-map stability

📢 **2025-07**: We have implemented a Mamba-based variant of Filter2Noise as an experimental alternative to the attention mechanism. However, preliminary results show that:

- **More parameters**: The Mamba implementation uses significantly more parameters (~8x increase) compared to the lightweight attention-based approach
- **Worse performance**: Initial testing indicates inferior denoising performance compared to the simple attention-based mechanism

## Method Overview

![Method Overview](method.png)
*Figure 1: (a) The F2N denoising pipeline. (b) The downsampling strategy, following [ZS-N2N](https://openaccess.thecvf.com/content/CVPR2023/papers/Mansour_Zero-Shot_Noise2Noise_Efficient_Image_Denoising_Without_Any_Data_CVPR_2023_paper.pdf). (c) Our proposed Euclidean Local Shuffle (ELS).*

## Key Features

- ✨ **Interpretable Denoising**: Visualizable filter parameters (σx, σy, σr) for understanding the denoising behavior.
- 🚀 **Lightweight Architecture**: Only 1.8k parameters for single-stage (F2N-S1) and 3.6k for two-stage (F2N-S2).
- 💡 **Self-Supervised Learning**: No clean reference images needed for training.
- 🖱️ **User-Controlled Denoising**: Post-training adjustment of filter parameters for region-specific denoising.

## Installation

```bash
pip install -r requirements.txt
```

The repository now contains three predictor backbones:

- `filter2noise.py`: original lightweight attention-based version
- `filter2noise_mamba.py`: experimental Mamba-based version
- `filter2noise_xlstm.py`: experimental xLSTM-based version

## Usage

### Basic Denoising

**Important:** Ensure your input CT image is normalized to the range [0, 1] before processing.
Run the main script to apply the denoising pipeline:

```bash
python filter2noise.py
```

For the experimental backbones, run:

```bash
python filter2noise_mamba.py
python filter2noise_xlstm.py
```

At the moment, we recommend `filter2noise.py` for the main method and for the strongest performance/efficiency trade-off. The Mamba and xLSTM variants are provided as research baselines and implementation references.

### Interactive Demo

Launch the Gradio interface for interactive denoising and parameter adjustment:

```bash
python demo.py
```

The interactive demo allows you to:

- Upload and denoise your own CT images.
- Visualize the predicted filter parameters (σx, σy, σr).
- Adjust filter parameters in specific regions using interactive controls.
- See real-time updates of the denoised result.

## Important Parameters

### Lambda (λ)

The parameter `λ` in the loss function balances noise reduction (`L_rec`) and edge preservation (`L_reg`):

```math
L_\text{total} = L_\text{rec} + \lambda \cdot L_\text{reg}
```

- **Low λ**: More aggressive noise reduction, potentially leading to blurring of fine details.
- **High λ**: Better preservation of edges and structures, but may leave more residual noise.
- **Recommended Starting Value**: `λ=350`. Adjust this value based on the specific image characteristics and desired denoising outcome.

### Other Parameters

- `patch_size`: Controls the granularity of adaptive filtering (default: `8`). Smaller patches adapt more locally.
- `num_stages`: Number of Attention-Guided Bilateral Filter (AGBF) stages (1 or 2). More stages can improve results but increase computation.
- `in_channels`: Number of input image channels (default: `1` for grayscale CT images).

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{sun2026filter2noise,
  title   = {Filter2Noise: a framework for interpretable and zero-shot low-dose CT image denoising},
  author  = {Sun, Yipeng and Schneider, Linda-Sophie and Mei, Siyuan and Wang, Jinhua and Hu, Ge and Gu, Mingxuan and Ye, Chengze and Wagner, Fabian and Song, Lan and Bayer, Siming and Maier, Andreas},
  journal = {Journal of Medical Imaging},
  volume  = {13},
  number  = {2},
  pages   = {024004},
  year    = {2026},
  doi     = {10.1117/1.JMI.13.2.024004},
  url     = {https://doi.org/10.1117/1.JMI.13.2.024004}
}
```

## License

This project is open source and available under the Creative Commons Attribution-NonCommercial 4.0 International License. See the [`LICENSE`](LICENSE) file for more details.
