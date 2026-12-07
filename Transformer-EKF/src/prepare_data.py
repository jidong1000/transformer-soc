from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from config import DATA_DIR
from data import Calculate_Delta_Ut


def prepare_csv(source, destination):
    """保留 MAT 中的原始行和字段，仅追加 SOC 和端电压残差。"""
    frame = pd.DataFrame(loadmat(source, variable_names=['meas'], simplify_cells=True)['meas'])
    ocv = loadmat(DATA_DIR / 'OCV_SOC_25C_C20.mat')
    ecm = loadmat(DATA_DIR / 'ECM_1RC_25C_HPPC.mat')

    frame['soc'] = 1 + frame['Ah'] / 2.9
    frame['Delta_Ut'] = Calculate_Delta_Ut(
        frame, ocv['SOC_list'], ocv['OCV_list'], ecm['R0'], ecm['R1'], ecm['C1'],
    )
    if not np.isfinite(frame[['soc', 'Delta_Ut']].to_numpy()).all():
        raise ValueError(f'{source.name} 的 SOC 或电压残差中有非有限值')

    frame.to_csv(destination, index=False, mode='x')
    return len(frame)


if __name__ == '__main__':
    parser = ArgumentParser(description='从 Panasonic 18650PF MAT 文件生成带标签的 CSV。')
    parser.add_argument('source', type=Path, help='原始 MAT 文件')
    parser.add_argument('output', type=Path, help='输出 CSV，若为相对路径则相对于 data 目录')
    args = parser.parse_args()

    destination = DATA_DIR / args.output
    rows = prepare_csv(args.source, destination)
    print(f'{destination.name}: {rows} rows')
