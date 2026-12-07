# Transformer-EKF 电压残差估计

Transformer 使用最近 100 个采样点的电流和电芯温度，预测窗口末点的端电压残差 `Delta_Ut`。残差定义为 `V_meas − V_ECM`，其中 `V_ECM` 由 25 °C 的 OCV–SOC 曲线和一阶 RC 模型计算。当前代码提供残差模型的训练和离线电压评估，EKF 闭环 SOC 精度尚待验证。

## 数据与训练

数据来自 Phillip Kollmeyer 在威斯康星大学麦迪逊分校采集的 Panasonic 18650PF 电芯数据。当前配置使用 25 °C 的 UDDS 和 US06 训练，共 269,771 个窗口，HWFTa 和 LA92 用于测试。文件清单和模型路径集中在 [src/config.py](src/config.py)。

窗口只在单个文件的连续片段内生成。相邻采样时间差须满足 `0 < Δt ≤ 0.2 s`。训练使用 Adam、MSE 损失、批大小 64、学习率 0.001，训练 10 轮。评估使用模型配套的训练集均值和标准差。

## 评估结果

| 测试工况 | 窗口数 | MSE（mV²） | MAE（mV） | RMSE（mV） | 最大绝对误差（mV） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 °C HWFTa | 74,964 | 3362.832 | 28.211 | 57.990 | 596.265 |
| 25 °C LA92 | 139,884 | 1324.276 | 24.289 | 36.391 | 405.579 |

## 运行

在仓库根目录下使用支持 CUDA 的 PyTorch 环境，安装 `pandas`、`scipy`、`tqdm` 和 `tensorboard`。

```powershell
python -B Transformer-EKF/src/evaluate.py
```

评估加载 `models/soc_transformer_Ut_drive_25degC_single2.pt` 和对应的 `.norm.json`。重新训练时运行下面的命令，结果保存到配置指定的模型路径。

```powershell
python -B Transformer-EKF/src/train.py
```

[prepare_data.py](src/prepare_data.py) 可将新的原始 `.mat` 转为 CSV。它保留原始行序和字段，追加 `soc = 1 + Ah / 2.9` 与 `Delta_Ut`，并拒绝覆盖已有文件。
