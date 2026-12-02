# 基于 Transformer 的电池 SOC 估计

使用 PyTorch Transformer Encoder，根据电压、电流和电池温度的时间序列估计电池荷电状态（State of Charge，SOC）。模型读取一个连续采样窗口，输出窗口最后一个采样点的 SOC。

## 快速开始

在项目根目录执行以下命令。当前训练和权重加载使用 CUDA。已验证的评估环境为 Python 3.11 和 PyTorch 2.6.0（CUDA 12.4）。安装时请选择与你的系统和显卡驱动匹配的 CUDA 版本。[PyTorch 安装指南](https://pytorch.org/get-started/locally/)

安装 PyTorch 后，安装其余依赖并确认 CUDA 可用。最后一条命令应输出 `True`。

```powershell
python -m pip install pandas tqdm tensorboard
python -c "import torch; print(torch.cuda.is_available())"
```

### 评估现有权重

项目已包含 `models/soc_transformer.pt`，可以直接在 HWFTa 数据上评估。

```powershell
python src/evaluate.py
```

现有权重在默认 100 点窗口下的实测结果如下，共 75,855 个评估样本。

| 指标 | 数值 |
| --- | ---: |
| MSE（均方误差） | 0.001139 |
| MAE（平均绝对误差） | 0.029854 |
| RMSE（均方根误差） | 0.033754 |
| MAX_ERROR（最大绝对误差） | 0.081574 |

SOC 标签按 0 到 1 的比例表示，此次评估的 MAE 约为 2.99 个百分点。

### 重新训练

训练脚本读取 UDDS 数据，默认运行 10 轮。训练完成后会覆盖 `models/soc_transformer.pt`。如需保留现有权重，请先备份。训练结束后可以再次运行 `python src/evaluate.py` 评估新权重。

```powershell
python src/train.py
```

### 查看训练曲线

每次训练会在 `runs/` 下创建一个以时间戳命名的目录，并按轮记录 `Loss/train`。

```powershell
python -m tensorboard.main --logdir runs
```

打开 [TensorBoard](http://localhost:6006) 查看各次训练的 MSE 曲线。

## 数据与预处理

| 文件 | 默认用途 |
| --- | --- |
| `data/25degC_UDDS.csv` | 训练，并提供标准化所用的均值和标准差 |
| `data/25degC_HWFTa.csv` | 跨工况评估 |
| `data/25degC_US06.csv` | 随附的额外工况数据，默认脚本未读取 |

CSV 中的 `Voltage`、`Current` 和 `Battery_Temp_degC` 是模型输入，`soc` 是标签。`Time` 和 `Ah` 保留在原始 CSV 中。使用自己的数据时，请保留输入和标签列名，按时间顺序排列各行，并确保每个文件至少有一个完整窗口的数据。

训练和评估都使用 UDDS 训练集的特征均值和标准差来标准化输入。滑动窗口的步长为 1，默认每个样本包含连续 100 行，标签取第 100 行的 `soc`。

## 默认配置

| 参数 | 默认值 |
| --- | --- |
| 窗口长度 `WIN_SIZE` | 100 个采样点 |
| 批大小 `BATCH_SIZE` | 64 |
| 学习率 `LEARNING_RATE` | 0.001 |
| 训练轮数 `EPOCH_NUM` | 10 |
| 优化器与损失函数 | Adam、MSELoss |
| 模型维度 / 注意力头数 / Encoder 层数 | 32 / 4 / 2 |
| 前馈层维度 / Dropout | 32 / 0.1 |

训练参数在 [`src/config.py`](src/config.py) 中。修改模型结构时，需要同步更新 [`src/train.py`](src/train.py) 和 [`src/evaluate.py`](src/evaluate.py) 中的模型定义。修改窗口长度或模型维度后，请使用对应配置的权重。

仅使用 CPU 时，训练入口的 `device` 需设为 `'cpu'`，评估脚本加载权重时需将 `map_location='cuda'` 改为 `map_location=device`。

## 项目结构

```text
transformer/
├── data/                  # 25 °C 工况 CSV
├── models/                # 模型权重
├── runs/                  # TensorBoard 训练日志
└── src/
    ├── config.py          # 路径与训练参数
    ├── data.py            # 特征标准化与滑动窗口数据集
    ├── model.py           # Transformer Encoder 与 SOC 回归层
    ├── train.py           # 训练与权重保存
    └── evaluate.py        # 权重加载与误差评估
```
