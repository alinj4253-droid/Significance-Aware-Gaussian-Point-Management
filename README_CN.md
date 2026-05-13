# Significance-Aware Pruning and Grouped Intervention Training for Gaussian Point Management

## 论文信息

**题目：** Significance-Aware Pruning and Grouped Intervention Training for Gaussian Point Management

**作者：** [Shengfang Pan](https://orcid.org/0009-0005-0879-599X), Yixin Zhou, Huanxin Zhu, Jinhe Su

**单位：** 集美大学

实验结果以论文报告为准。复现实验可能受到数据准备、硬件环境和软件版本影响。

## 方法概述

本项目沿用 3DGS / GS-LPM 的训练框架，并加入两个点管理模块：

1. **重要性感知剪枝：** 当场景结构相对稳定后，维护 Gaussian 的长期可见性、不透明度贡献、梯度响应和局部相关信息。在保护高价值点和新生成点的前提下，逐步删除长期低价值 Gaussian。
2. **分组干预训练：** 剪枝后继续区分剩余 Gaussian 的优先级。低优先级 Gaussian 不直接删除，而是在部分训练步骤中随机降低 opacity，临时减少成像参与，从而削弱冗余点参与并缓解训练后期共适应。

目标是在保持接近 GS-LPM 重建质量的同时，减少训练时间和 Gaussian 点数量。

## 环境配置

```bash
conda env create -f environment.yml
conda activate lpm
```

如果 CUDA 扩展没有自动编译，可手动安装：

```bash
pip install -e ./submodules/diff-gaussian-rasterization
pip install -e ./submodules/simple-knn
pip install -e ./LightGlue
```

CUDA 扩展编译需要匹配的 NVIDIA 驱动、CUDA 工具链和编译器。

## 数据准备

数据组织方式与 3D Gaussian Splatting / GS-LPM 保持一致：

```text
data/
└── scene_name/
    ├── images/
    └── sparse/
        └── 0/
```

自定义数据需要先使用 COLMAP 或 `convert.py` 生成相机位姿和稀疏点云。

## 训练命令

示例脚本：

```bash
bash scripts/train.sh
```

对应命令骨架：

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

## 评估命令

先渲染测试视角：

```bash
bash scripts/render.sh
```

再计算指标：

```bash
bash scripts/eval.sh
```

底层命令为：

```bash
python render.py -s /path/to/dataset -m ./outputs/example --iteration 22000 --skip_train
python metrics.py -m ./outputs/example
```

## 引用方式

## 致谢

本代码基于 3D Gaussian Splatting、GS-LPM、LightGlue、diff-gaussian-rasterization 和 simple-knn。使用或发布时请遵守并引用相关上游项目。

## 开源协议

本发布包保留原始 3D Gaussian Splatting 的协议文本，见 `LICENSE` 和 `LICENSE.md`。第三方组件仍遵循各自的协议声明。
