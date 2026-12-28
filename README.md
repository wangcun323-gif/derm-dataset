# HAM10000 皮肤镜七类病变分类训练框架（Windows 16G 独显适配版）

本仓库包含面向 **HAM10000**（7 类皮肤镜病变：`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`）的数据体检、无损去重清洗、病灶级防泄露划分，以及一套可跨机器一键运行的 PyTorch 训练与评测代码，支持以下模型对比实验：

- **CNN 强基线**：`resnet50`、`convnext_small`
- **通用自监督视觉基础模型**：`dinov2_vits14`、`dinov2_vitb14`、`dinov2_vitl14`
- **皮肤科专科基础模型（Nature Medicine 2025）**：`panderm_base`（ViT-B/16）、`panderm_large`（ViT-L/16，完整兼容官方 `q_bias/v_bias` 与 LayerScale `gamma_1/gamma_2` 权重）

---

## 一、Windows 16G 独显新电脑：一键环境配置

### 1. 拉取仓库
```powershell
git clone https://github.com/wangcun323-gif/derm-dataset.git
cd derm-dataset
```

### 2. 创建 Conda 环境并安装 CUDA 版 PyTorch
> 先在终端运行 `nvidia-smi` 确认已安装 NVIDIA 驱动（CUDA Version ≥ 12.1 推荐用 `cu124`，≥ 11.8 可用 `cu118`）。

```powershell
conda create -n derm python=3.11 -y
conda activate derm

# 安装 CUDA 12.4 版 PyTorch（RTX 30/40/50 系均适用）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装项目其余依赖
pip install -r requirements.txt

# 验证 GPU 可用（应输出 CUDA: True 及您的 16G 显卡型号）
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

---

## 二、准备 HAM10000 数据（二选一）

### 方式 A：从旧电脑拷贝（推荐，2 分钟完成）
将以下两项放入本仓库的 `公开数据集\HAM10000\` 目录：
1. `ISIC2018_Task3_Training_Input.zip`（2.58 GB）
2. `cleaned\` 文件夹（含 `train.csv`、`val.csv`、`test.csv`、`ham10000_clean_all.csv`）

然后执行一键解压（自动解压 10,015 张图至 `公开数据集\HAM10000\images\`）：
```powershell
python scripts/unpack_ham10000.py
```

### 方式 B：新电脑直接联网下载并自动清洗划分（约 10 分钟）
```powershell
python scripts/download_ham10000.py
python scripts/unpack_ham10000.py
python scripts/audit_ham10000.py
python scripts/find_true_dups_and_report.py
python scripts/clean_and_split_ham10000.py
```

---

## 三、推荐实验顺序与 16G 显存调优命令

> 所有命令均已默认开启 **AMP 混合精度（自动优先 `bf16`）**、**皮肤镜专用旋转/翻转/轻度色彩增强**、**`WeightedRandomSampler` 类别不平衡采样**、**差分学习率（分类头 10×）**、**按 `val BACC` 自动保存最佳模型** 及 **测试集 4× TTA 评测**。

### 实验 1：ConvNeXt-Small 强基线（约 5–8 分钟，显存 ~5 GB）
```powershell
python src/train.py --model convnext_small --epochs 30 --batch-size 64 --grad-accum 1 --lr 1e-4 --exp-name convnext_small_baseline
```

### 实验 2：DINOv2 ViT-B/14（通用视觉基础模型，约 8–12 分钟，显存 ~7 GB）
```powershell
python src/train.py --model dinov2_vitb14 --epochs 30 --batch-size 32 --grad-accum 2 --lr 5e-5 --exp-name dinov2_vitb14
```
*(若国内下载 HuggingFace 权重较慢，运行前在 PowerShell 先执行：`$env:HF_ENDPOINT="https://hf-mirror.com"`)*

### 实验 3：PanDerm（皮肤科专科基础模型）
先下载官方预训练权重（放至 `checkpoints\` 目录，已在 `.gitignore` 中自动忽略）：
- **PanDerm_Base（ViT-B/16）**：https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB/view
- **PanDerm_Large（ViT-L/16）**：https://drive.google.com/file/d/1SwEzaOlFV_gBKf2UzeowMC8z9UH7AQbE/view

然后一键微调：
```powershell
# PanDerm-Base（显存 ~6 GB，速度快）
python src/train.py --model panderm_base --pretrained-path checkpoints/panderm_bb_data6_checkpoint-499.pth --epochs 30 --batch-size 32 --grad-accum 2 --lr 5e-5 --exp-name panderm_base

# PanDerm-Large（显存 ~9–11 GB，开启梯度检查点稳跑 16G 显存）
python src/train.py --model panderm_large --pretrained-path checkpoints/panderm_ll_data6_checkpoint-499.pth --grad-checkpointing --epochs 30 --batch-size 16 --grad-accum 4 --lr 3e-5 --exp-name panderm_large
```

### 可选：独立 8× TTA 评测 & 5 折交叉验证
```powershell
# 对训练好的最佳模型做 8 倍旋转翻转 TTA 评测
python src/evaluate.py --checkpoint outputs/convnext_small_baseline/best.pt --split test --tta 8x

# 5 折交叉验证（依次指定 --fold 0..4）
python src/train.py --model convnext_small --fold 0 --epochs 30 --batch-size 64 --grad-accum 1
```

---

## 四、每次训练自动生成的输出文件（`outputs/<exp-name>/`）

| 文件名 | 说明 |
| :--- | :--- |
| `best.pt` | 验证集 **BACC（平衡准确率）** 最高时的模型权重 |
| `history.csv` | 每个 epoch 的训练/验证损失、BACC、Weighted F1、Macro F1、AUC、`mel`/`bcc` 召回率 |
| `test_metrics.json` | 测试集完整多指标 JSON 报告 |
| `confusion_matrix.png` | 测试集归一化混淆矩阵图（含数量与百分比） |
| `test_predictions.csv` | 每张测试图的预测类别与七类概率 |
| `test_errors_sorted.csv` | 按置信度降序排列的错分病例（方便结合 `皮肤镜七类鉴别提示词.txt` 做错误分析） |

---

## 五、常见问题排查（Windows）
1. **如果 `DataLoader` 在 Windows 下报多进程内存错误**：把 `--num-workers 4` 改为 `--num-workers 2` 或 `--num-workers 0`。
2. **如果 `timm` 从 HuggingFace 下载预训练权重超时**：在 PowerShell 运行 `$env:HF_ENDPOINT="https://hf-mirror.com"` 后重新执行训练命令。
3. **本机无 GPU 想先测试代码能否跑通**：加 `--debug --no-pretrained` 参数即可在 1 分钟内用 64 张图跑完完整流程。
