# 基于 Transformer 的电池 SOC 估计

模型根据电压（`Voltage`）、电流（`Current`）和实测电芯温度（`Battery_Temp_degC`），估计连续 100 个采样点中最后一点的 SOC。训练标签为 CSV 中的 `soc`，采用 0 到 1 的数值表示。

## 数据与训练

数据来自 Phillip Kollmeyer 在威斯康星大学麦迪逊分校采集的 Panasonic 18650PF 电芯数据。当前配置使用 25 °C 的 UDDS 和 US06 训练，共 269,771 个窗口，HWFTa 和 LA92 用于测试。文件清单和模型路径集中在 [src/config.py](src/config.py)。

每份 CSV 按采样时间切段，相邻采样时间差须满足 `0 < Δt ≤ 0.2 s`。模型在连续片段内取 100 点窗口，使用 Adam、MSE 损失、批大小 64、学习率 0.001，训练 10 轮。评估复用训练集的归一化参数。

## 评估结果

| 测试工况 | 窗口数 | MSE | MAE | RMSE | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 °C HWFTa | 74,964 | 0.000477 | 0.018351 | 0.021845 | 0.066099 |
| 25 °C LA92 | 139,884 | 0.000099 | 0.007158 | 0.009963 | 0.111998 |

表中沿用评估脚本的 SOC 比例尺度。例如 HWFTa 的 MAE 为 1.8351 个 SOC 百分点。

## 运行

在仓库根目录下使用已安装 PyTorch、`pandas`、`tqdm` 和 `tensorboard` 的 Python 环境。训练使用 CUDA，评估会按可用设备选择 CUDA 或 CPU。

```powershell
python -B pred_soc/src/evaluate.py
```

评估加载 `models/soc_transformer_drive_25degC.pt` 和同名的 `.norm.json`。重新训练时运行下面的命令，结果保存到配置指定的模型路径。

```powershell
python -B pred_soc/src/train.py
```

此前的 HPPC 实验说明与结果见提交 `0ef76bc` 中的 `pred_soc/README.md`。
