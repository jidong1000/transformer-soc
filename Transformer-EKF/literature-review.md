# Panasonic 18650PF 的 Transformer 与 EKF 文献笔记

2026 年 12 月 5 日。检索围绕锂离子电池 ECM 与 EKF、用神经网络改善端电压模型、Transformer 直接估计 SOC，以及同款 Panasonic 18650PF 的实证研究。优先核对原始论文、作者稿和数据发布页。以方法相关性、发表渠道和验证设计筛选文献，以下是这次能核实并直接用于项目设计的代表性研究。

## 原始研究怎么做

| 研究 | 输入、输出和验证设计 | 对本项目的启发 |
| --- | --- | --- |
| Plett，*Journal of Power Sources*，2004，EKF 系列第 2、3 篇 | 电池模型描述 OCV、欧姆压降、动态极化、迟滞及温度。EKF 用实测负载端电压与模型预测值的差修正状态，并讨论初始化及状态与参数估计。 | 保留安时积分和 RC 状态预测，将可学习项放进端电压观测函数。[第 2 篇](https://www.sciencedirect.com/science/article/abs/pii/S037877530400360X) · [第 3 篇](https://doi.org/10.1016/j.jpowsour.2004.02.033) |
| Hu、Li、Peng，*Journal of Power Sources*，2012 | 在两类电芯、三个温度下比较 12 种 ECM，比较模型复杂度、误差和同化学体系不同电芯上的泛化。 | 加一条 RC 支路是可检验的物理基线。更复杂的模型是否值得用，需要按验证工况比较。[论文](https://doi.org/10.1016/j.jpowsour.2011.10.013) |
| Kollmeyer，2018，Panasonic 18650PF 原始数据 | 数据含动态驾驶、HPPC、阻抗和容量表征。原始数据说明给出 2.9 Ah 标称容量，驾驶工况覆盖多个温度。 | 现有 MATLAB 工程已有同一数据集的额外 25 °C 驾驶记录，可以扩大按整条工况划分的实验。[数据来源](https://data.mendeley.com/datasets/wykht8y7tg/1) |
| Kollmeyer、Hackl、Emadi，*IEEE ITEC*，2017 | 比较串联电阻、Warburg 阻抗增强、双 RC 等电池模型，分别用脉冲时域和 EIS 频域做参数辨识，并用不同温度和驾驶工况验证。 | HPPC 辨识和独立驾驶验证可以配合使用。具体参数与电路阶数需用目标电芯的数据确认。[作者机构的原始摘要](https://experts.mcmaster.ca/scholarly-works/1507754) |
| Chemali 等，*IEEE Transactions on Industrial Electronics*，2018 | LSTM 每步读实测端电压、电流、电芯温度，直接输出 SOC。按完整不同工况划分训练与测试，考察温度、初值及训练工况数量。 | 复用这三个输入的直接 SOC 模型可作为独立对照。其标签和 Transformer 电压补偿器的标签分别是 SOC 和电压模型误差。[作者稿](https://mplab.ee.columbia.edu/sites/mplab.ee.columbia.edu/files/content/Publications/Chemali2017.pdf) |
| Hannan 等，*Scientific Reports*，2021 | Transformer 编码最近 400 个采样点的端电压、电流和电芯温度。先掩码重建输入做自监督预训练，再用参考 SOC 监督输出。主实验用 LG HG2，另外在 Panasonic 18650PF 上验证迁移。表 4 的 Panasonic SOC RMSE 为 2.71 个百分点（从头训练）、2.36（用 LG 预训练，再用 Panasonic 训练）、11.31（只用 LG 训练后直接测试 Panasonic）。 | 支持直接 SOC 路线，也显示跨电芯输入分布与微调的影响。400 点对应论文的任务和采样设定，可供窗口长度消融参考。[论文全文与表 4](https://scholars.cityu.edu.hk/ws/portalfiles/portal/192338026/191689719.pdf) |
| Shen 等，*Journal of Energy Storage*，2022 | Transformer 用电流、电压和温度序列直接估计 SOC，I&I 自适应观测器减小输出波动。该项以原始摘要核对。 | 给出了 Transformer 和观测器级联的先例，适合直接 SOC 路线。[论文](https://doi.org/10.1016/j.est.2021.103768) |
| Bao 等，*IEEE Transactions on Vehicular Technology*，2024，TTSNet | 用滑窗和注意力融合电压、电流和温度分支，网络输出 SOC，再用 KF 平滑。论文摘要覆盖公开电池测试和车辆运行数据。 | 当任务是把现有 `pred_soc` 输出平滑时，这是最直接的参考之一。[论文](https://ieeexplore.ieee.org/abstract/document/10382587) |
| Charkhgard、Farrokhi，*IEEE Transactions on Industrial Electronics*，2010 | 通过充电数据离线训练神经网络来构成 EKF 状态空间模型，状态包括上一采样点的端电压和当前 SOC，在线递归估计 SOC。该项以原始摘要核对。 | 明确了历史电压可以参与某些模型的预测，但其可用性取决于观测方程和时序设计。[论文](https://doi.org/10.1109/TIE.2010.2043035) |
| Tu 等，*Applied Energy*，2023 | HYBRID-1 用物理模型状态、电流等变量训练前馈网络，学习实测与物理模型输出端电压之差。HYBRID-2 用机理信息直接预测全量端电压。用电化学模型与非线性等效电路做实例，验证端电压预测和跨老化阶段的性能。 | 最直接支持电压残差标签的高相关研究之一。加入物理状态可以作为特征消融。该研究验证的是电压动态。[作者稿第 2、4 节](https://shadow.merl.com/publications/docs/TR2022-155.pdf) |
| Kuzhiyil 等，*Applied Energy*，2024 | 把神经网络嵌进带热与扩散的 ECM 状态方程，用多个工况验证端电压和温度预测。 | 支持保留物理结构并学习缺失动态。既可修正状态动态，也可像本项目这样先试观测电压加法修正。[论文](https://doi.org/10.1016/j.apenergy.2024.123692) |
| Hailemichael、Ayalew，*Journal of Energy Storage*，2025 | 在一阶 RC 上加残差神经网络，用端电压和温度等可测输出约束混合模型，并引入神经观测器识别初始状态。 | 一阶 RC 与残差网络的直接先例。其研究重点是混合建模、分解与持续学习。[论文](https://doi.org/10.1016/j.est.2024.115105) |
| Guo 等，*International Journal of Electrical Power & Energy Systems*，2025 | 将 FreTS 网络作为虚拟电路元件嵌入 ECM，用结合状态方程的迭代损失训练，再进行在线 SOC 估计。 | 支持比较物理状态模型的改进与数据驱动的补偿。使用的是频域 MLP 架构。[论文](https://doi.org/10.1016/j.ijepes.2025.110896) |
| Che 等，*Nature Communications*，2026 | 用 ECM 滤波得到先验 SOC、SOH，加入测量和机理特征。比较直接给出修正状态的模型，以及给出状态预测误差的模型，并测试不同电芯、温度与负载。 | 如果目标成为直接降低 SOC 误差，可以考虑学 `SOC_ref − SOC_prior`。这是对先验状态的补偿，标签单位与端电压补偿不同。[论文](https://www.nature.com/articles/s41467-025-67565-z) |
| Zhao 等，*Journal of Energy Storage*，2026 | Transformer 从传感器序列和健康状态适配二阶 RC 参数、噪声与偏置，KF 递归估计 SOC。用 LFP 的 DST/FUDS 做训练、留出 US06，并跨温度验证。此处只采用原始摘要能够核对的结论。 | 提供 Transformer 在滤波器内部调节物理模型和统计量的先例。当前项目可以从单个电压修正量开始，逐个变量做消融。[论文](https://www.sciencedirect.com/science/article/abs/pii/S2352152X2600397X) |
| Valladolid 等，*Batteries*，2026 | 用 LSBoost 学习 `V_meas − V_ECM` 并加回 1RC/2RC 观测方程。使用电流及历史描述量、温度，以及一些物理状态和整车可用信号。闭环用 EKF 的预测 SOC，从同一辆车的数据中留出 16 条完整路线。主要配置把残差在雅可比计算中视为局部常量，并用有限差分做敏感性比较。 | 与本项目最接近的观测方程先例。SOC 参考是 BMS 报告值，且多重比较校正后预设的成对差异未达显著。证据适用于其验证范围，Transformer 与 18650PF 要另做实验。[论文第 2.5、3.5、3.6 节](https://www.mdpi.com/2313-0105/12/9/379) |
| Li、Geng，*Energies*，2026 | 给 2RC–EKF 增加慢电压偏置状态，再用 CNN 学习当前电压相对于 EKF 先验预测的剩余误差。网络输入截至上一拍，包含电流、电压、温度、历史创新和 EKF 先验。用创新门控决定是否施加修正。在论文表 4 的 LFP 实验，SOC RMSE 相比标准 EKF 在 FUDS 从 3.70 降到 3.46 个百分点，在 US06 从 2.94 到 2.96 个百分点。 | 历史实测电压与历史创新可以用于因果预测。该实验强调初始 SOC、闭环评分及简单残差基线。论文的门控用当前创新判定，属于滤波器的一部分。[论文第 3 节、表 4](https://www.mdpi.com/1996-1073/19/23/5737) |
| Akpinar，*Batteries*，2026，BATTLM | 同款 Panasonic 数据上，25 °C 的 Cycle 4 与 US06 模型阶数验证中，1RC 和 2RC 的平均电压 RMSE 分别约 50.4 和 44.1 mV，3RC 约 43.0 mV。 | 支持把 2RC 放入物理对照组。表 3 评分的是论文特定辨识方法下的端电压。[论文表 3](https://www.mdpi.com/2313-0105/12/9/373) |

此前提到的 arXiv:2605.06419 已被作者撤回。作者说明报告的收益依赖整条测试轨迹参与 SOC 计算。因此本笔记的设计依据来自上述研究。[撤回说明](https://arxiv.org/abs/2605.06419)

## 本地一阶 RC 回放

用现有 MATLAB 的 `R0 = 0.0236 Ω`、`R1 = 0.017086 Ω`、`C1 = 59.6 F`、25 °C C20 OCV 表、各 CSV 的参考 `soc`，按 `I = -Current` 和实际 `dt` 递推开环极化电压。一阶 RC 时间常数约为 1.02 s。每条 CSV 首点以 `Up = 0` 初始化，全文件递推。统计时按现有数据代码的规则在 `dt ≤ 0` 或 `dt > 0.2 s` 处断开窗口，只统计具备 100 个连续采样点的窗口末点。电压误差按 `Voltage − V_rc_ref` 计算。[EKF 参数与参考 SOC](D:/project/matlab_project/BMS/SOC/SOC_EKF.m:9) · [现有切窗规则](D:/project/BMS/transformer/Transformer-EKF/src/data.py:36)

| 工况 | 有效点数 | 电芯温度范围（°C） | 残差均值（mV） | 整体 RMSE（mV） | 参考 SOC 低于 20% 时 RMSE（mV） |
| --- | ---: | ---: | ---: | ---: | ---: |
| UDDS | 222503 | 25.6–27.1 | −8.36 | 19.00 | 41.07 |
| HWFTa | 74964 | 25.6–29.8 | −43.21 | 68.61 | 154.40 |
| US06 | 47268 | 25.6–33.0 | −42.74 | 58.70 | 82.74 |

这些是已知参考 SOC 时的开环物理电压误差。工况、SOC、负载和电芯自热同时变化，单凭表格无法确定哪一种因素造成偏差。现有 OCV 表按 C20 选取区间的实测放电量约 2.995 Ah 归一化，CSV 驾驶参考 SOC 与 MATLAB EKF 均使用 2.9 Ah。两处对 SOC 标尺的差异在辨识残差前值得单独检查，容量选择应来自独立容量试验或开发集。[OCV 表生成](D:/project/matlab_project/BMS/SOC/OCV_SOC.m:11) · [参考 SOC 公式](D:/project/matlab_project/BMS/SOC/SOC_EKF.m:17)

## 建议的模型和验证

1. **第一版网络输入两个通道。** 取截至 `k` 的 `I = -Current` 和 `Battery_Temp_degC`，先沿用 100 点窗口。现有驾驶数据约 10 Hz，100 点约 10 s。以 100 点为起点，在开发集比较更长时间窗或加入因果低通电流特征。`Time` 用于 `dt` 和切窗，`Ah` 和 `soc` 用于离线构造参考。`Voltage[k]` 用于标签和创新，任何由它直接计算的当前 `Power` 同样应留在输入之外。历史实测电压若纳入后续实验，应严格滞后并单独验证。
2. **标签是窗口末点的一阶 RC 端电压误差。** `V_rc_ref[k] = OCV(soc_ref[k]) − R0*I[k] − Up_rc[k]`。`Up_rc` 按实际采样间隔和上一采样点电流开环递推。设 `y[k] = Voltage[k] − V_rc_ref[k]`，每窗输出一个单位为 V 的数。标签中的参考 SOC 来自已知起始状态和截至当前的安时积分，ECM 参数与 OCV 表先定下来。选用与在线一致的符号、初始化假设和采样策略。传感器噪声、OCV 标尺偏差及物理参数失配都可能出现在该误差中。
3. **在线改端电压观测。** `V_pred[k] = OCV(soc_ekf_pred[k]) − R0*I[k] − Up_ekf_pred[k] + delta_v_hat[k]`。再用 `Voltage[k] − V_pred[k]` 更新状态。第一版的网络只依赖当前与历史电流和温度，对当前 EKF 状态的偏导为零，可沿用物理观测雅可比。如果第二版加 SOC 条件，在线用校正前 `soc_ekf_pred`，在训练或验证时用因果 EKF 回放和初始 SOC 扰动检查先验误差的影响。完整雅可比应包含补偿项对当前 SOC 的偏导，若冻结残差须将其作为近似验证。两通道版可以先在 Python 按时间顺序生成补偿，再导入 MATLAB [EKF.m](D:/project/matlab_project/BMS/SOC/EKF.m:41)。
4. **按整条工况验证。** 现有原始目录包含 25 °C 的 Cycle 1–4、HWFTa/b、LA92、NN、UDDS 和 US06。公开数据中的混合工况包含标准片段，划分时要核对重复轨迹并按记录归组。先用多个互补的工况开发，把归一化、窗口长度、物理参数和噪声调整都限制在开发数据。最终在独立工况比较当前 1RC–EKF、重新辨识的 1RC 或 2RC–EKF、1RC 加简单残差回归和 1RC 加 Transformer。残差模型用同样的信息与划分。`pred_soc` 可另外作为直接预测 SOC 的比较。
5. **电压与 SOC 分别评分。** 用 mV 记录校正前的端电压 RMSE 和平均偏差，用百分点记录完整闭环 SOC RMSE。分别用参考初值和带偏差的初值，报告收敛时间与低 SOC 区间表现。同一 1RC 下首轮固定相同 `P/Q/R` 以隔离观测模型的影响，2RC 用相同的开发集调参规则。如果电压变准而 SOC 没改善，看 `K_soc`、OCV 斜率和创新统计，再只用验证集调噪声。该设计和本地开环回放尚未给出 Transformer 的闭环实测收益。
