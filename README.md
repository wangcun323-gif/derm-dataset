# HAM10000 皮肤镜七类病变分类训练框架（Windows 8G / 16G 独显适配版）

本仓库包含面向 **HAM10000**（7 类皮肤镜病变：`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`）的数据体检、无损去重清洗、病灶级防泄露划分，以及一套可跨机器一键运行的 PyTorch 训练与评测代码，支持以下模型对比实验：

- **CNN 强基线**：`resnet50`、`convnext_small`
- **通用自监督视觉基础模型**：`dinov2_vits14`、`dinov2_vitb14`、`dinov2_vitl14`
- **皮肤科专科基础模型（Nature Medicine 2025）**：`panderm_base`（ViT-B/16）、`panderm_large`（ViT-L/16，完整兼容官方 `q_bias/v_bias` 与 LayerScale `gamma_1/gamma_2` 权重）

---

## 一、Windows 独显新电脑：一键环境配置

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

# 验证 GPU 可用（应输出 CUDA: True 及您的显卡型号）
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

## 三、推荐实验顺序与显存调优命令（8G / 16G 通用）

> 所有命令均已默认开启 **AMP 混合精度（自动优先 `bf16`）**、**皮肤镜专用在线实时旋转/翻转/轻度色彩增强**、**`WeightedRandomSampler` 平方根平衡采样（`power=0.5`）**、**差分学习率（分类头 10×）**、**按综合分 `0.5*BACC + 0.5*MacroF1` 自动保存最佳模型** 及 **测试集 4× TTA 评测**。  
> **显存换算原则**：8G 显存通过“减半 `batch-size` + 翻倍 `grad-accum`”保持等效 `batch_size = 64`，**训练效果与 16G 完全等价**。

---

### A. 8G 显存推荐命令（最稳，推荐按顺序跑这 3 个模型）

#### 实验 1：ConvNeXt-Small 强基线（显存 ~3.5 GB）
```powershell
python src/train.py --model convnext_small --epochs 30 --batch-size 32 --grad-accum 2 --lr 1e-4 --exp-name convnext_small_baseline
```

#### 实验 2：DINOv2 ViT-B/14（通用视觉大模型，显存 ~4–5 GB）
```powershell
python src/train.py --model dinov2_vitb14 --epochs 30 --batch-size 16 --grad-accum 4 --lr 5e-5 --exp-name dinov2_vitb14
```
*(若国内下载 HuggingFace 权重较慢，运行前在 PowerShell 先执行：`$env:HF_ENDPOINT="https://hf-mirror.com"`；若显存仍紧张，可追加 `--grad-checkpointing` 降至 ~2.5 GB)*

#### 实验 3：PanDerm-Base（皮肤科专科大模型，ViT-B/16，8G 显存首选，显存 ~4–5 GB）
> PanDerm 有 `Base`（中杯 86M）和 `Large`（大杯 304M）两个版本，**二选一即可**；8G 显存直接跑 `PanDerm-Base` 最稳，且与 `DINOv2 ViT-B/14` 同量级最便于公平对比。

先下载官方权重至 `checkpoints\` 目录（已在 `.gitignore` 中自动忽略）：
- **PanDerm_Base（推荐 8G）**：https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB/view
- **PanDerm_Large（可选，推荐 16G）**：https://drive.google.com/file/d/1SwEzaOlFV_gBKf2UzeowMC8z9UH7AQbE/view

```powershell
# 8G 显存首选：PanDerm-Base 全参数微调
python src/train.py --model panderm_base --pretrained-path checkpoints/panderm_bb_data6_checkpoint-499.pth --epochs 30 --batch-size 16 --grad-accum 4 --lr 5e-5 --exp-name panderm_base
```

*(可选：如想在 8G 显存尝试 `PanDerm-Large`，可先关闭浏览器等占显存软件后尝试 `--grad-checkpointing --batch-size 4 --grad-accum 16 --lr 3e-5`（约 6.5–7.5 GB）；若仍报 OOM，追加 `--linear-probe` 仅训分类头，显存仅 ~1.5 GB。)*

---

### B. 16G+ 显存高速命令（可直接使用更大 batch 与 PanDerm-Large）

```powershell
# 实验 1：ConvNeXt-Small（显存 ~5 GB）
python src/train.py --model convnext_small --epochs 30 --batch-size 64 --grad-accum 1 --lr 1e-4 --exp-name convnext_small_baseline

# 实验 2：DINOv2 ViT-B/14（显存 ~7 GB）
python src/train.py --model dinov2_vitb14 --epochs 30 --batch-size 32 --grad-accum 2 --lr 5e-5 --exp-name dinov2_vitb14

# 实验 3a：PanDerm-Base（显存 ~6 GB）
python src/train.py --model panderm_base --pretrained-path checkpoints/panderm_bb_data6_checkpoint-499.pth --epochs 30 --batch-size 32 --grad-accum 2 --lr 5e-5 --exp-name panderm_base

# 实验 3b：PanDerm-Large（显存 ~9–11 GB）
python src/train.py --model panderm_large --pretrained-path checkpoints/panderm_ll_data6_checkpoint-499.pth --grad-checkpointing --epochs 30 --batch-size 16 --grad-accum 4 --lr 3e-5 --exp-name panderm_large
```

### 可选：独立 8× TTA 评测 & 5 折交叉验证
```powershell
# 对训练好的最佳模型做 8 倍旋转翻转 TTA 评测
python src/evaluate.py --checkpoint outputs/convnext_small_baseline/best.pt --split test --tta 8x

# 5 折交叉验证（依次指定 --fold 0..4；8G 显存改用 --batch-size 32 --grad-accum 2）
python src/train.py --model convnext_small --fold 0 --epochs 30 --batch-size 32 --grad-accum 2
```

---

## 四、每次训练自动生成的输出文件（`outputs/<exp-name>/`）

| 文件名 | 说明 |
| :--- | :--- |
| `best.pt` | 验证集综合分（**`0.5×BACC + 0.5×MacroF1`**）最高时的模型权重 |
| `history.csv` | 每个 epoch 的训练/验证损失、BACC、Weighted F1、Macro F1、AUC、`mel`/`bcc` 召回率 |
| `test_metrics.json` | 测试集完整多指标 JSON 报告 |
| `confusion_matrix.png` | 测试集归一化混淆矩阵图（含数量与百分比） |
| `test_predictions.csv` | 每张测试图的预测类别与七类概率 |
| `test_errors_sorted.csv` | 按置信度降序排列的错分病例（方便结合 `皮肤镜七类鉴别提示词.txt` 做错误分析） |

---

## 五、常见问题排查（Windows）
1. **8G 显存突然变得极慢或报 OOM**：打开任务管理器 → 性能 → GPU，若“共享 GPU 内存”飙升，说明显存溢到内存了；请按上面 **8G 显存推荐命令** 减小 `--batch-size` 并等比增大 `--grad-accum`（必要时加 `--grad-checkpointing`）。
2. **如果 `DataLoader` 在 Windows 下报多进程内存错误**：把 `--num-workers 4` 改为 `--num-workers 2` 或 `--num-workers 0`。
3. **如果 `timm` 从 HuggingFace 下载预训练权重超时**：在 PowerShell 运行 `$env:HF_ENDPOINT="https://hf-mirror.com"` 后重新执行训练命令。
4. **本机无 GPU 想先测试代码能否跑通**：加 `--debug --no-pretrained` 参数即可在 1 分钟内用 64 张图跑完完整流程。
