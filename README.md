# Significance-Aware Pruning and Grouped Intervention Training for Gaussian Point Management

## Paper Information

**Title:** Significance-Aware Pruning and Grouped Intervention Training for Gaussian Point Management

**Authors:** [Shengfang Pan](https://orcid.org/0009-0005-0879-599X), Yixin Zhou, Huanxin Zhu, Jinhe Su

**Institution:** Jimei University

Experimental results should follow the paper. Reproduction may be affected by dataset preparation, hardware, and software versions.

## Method Overview

This project follows the 3DGS / GS-LPM training framework and adds two point-management modules:

1. **Significance-Aware Pruning:** after the scene structure becomes relatively stable, the training loop tracks long-term visibility, opacity contribution, gradient response, and local relevance of Gaussians. Long-term low-value Gaussians are progressively removed while newly generated and high-value points are protected.
2. **Grouped Intervention Training:** after pruning, remaining Gaussians are grouped by priority. Low-priority Gaussians are not directly deleted. Instead, their opacity is randomly reduced in selected training steps to temporarily weaken redundant imaging participation and mitigate late-stage co-adaptation.

The goal is to reduce training time and Gaussian count while keeping reconstruction quality close to GS-LPM.

## Installation

```bash
conda env create -f environment.yml
conda activate lpm
```

If the CUDA extensions are not built automatically, install them manually:

```bash
pip install -e ./submodules/diff-gaussian-rasterization
pip install -e ./submodules/simple-knn
pip install -e ./LightGlue
```

CUDA extension compilation requires a compatible NVIDIA driver, CUDA toolkit, and compiler.

## Dataset Preparation

Use the same dataset layout as 3D Gaussian Splatting / GS-LPM:

```text
data/
└── scene_name/
    ├── images/
    └── sparse/
        └── 0/
```

For custom data, use COLMAP or `convert.py` to generate camera poses and sparse point clouds.

## Training

Example script:

```bash
bash scripts/train.sh
```

Equivalent command skeleton:

```bash
python -u train.py \
  -s /path/to/dataset \
  --eval \
  -m ./outputs/example \
  --iterations 22000 \
  --test_iterations 7000 22000 \
  --save_iterations 22000 \
  --densify_from_iter 500 \
  --densify_until_iter 15000 \
  --reset_from_iter 500 \
  --reset_until_iter 15000 \
  --densification_interval 100 \
  --reset_interval 100 \
  --angle 45 \
  --Grouping \
  --grouping_method Opacity-weighted \
  --grouping_from_iter 16000 \
  --grouping_late_from_iter 16000 \
  --grouping_until_iter 22000 \
  --grouping_interval_main 500 \
  --grouping_interval_late 250 \
  --regularization_mode dropout \
  --dropout_rate 0.06 \
  --dropout_opacity 0.02 \
  --significance_pruning \
  --significance_from_iter 9000 \
  --significance_until_iter 12000 \
  --significance_interval 250
```

## Evaluation

Render test views first:

```bash
bash scripts/render.sh
```

Then compute metrics:

```bash
bash scripts/eval.sh
```

Underlying commands:

```bash
python render.py -s /path/to/dataset -m ./outputs/example --iteration 22000 --skip_train
python metrics.py -m ./outputs/example
```

## Citation

## Acknowledgements

This codebase builds on 3D Gaussian Splatting, GS-LPM, LightGlue, diff-gaussian-rasterization, and simple-knn. Please follow and cite the corresponding upstream projects when using or releasing this code.

## License

This release keeps the original 3D Gaussian Splatting license text in `LICENSE` and `LICENSE.md`. Third-party components retain their own license terms.
