import pandas as pd
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from config import DATA_DIR, FEATURE_COLS, WIN_SIZE

def Calculate_Delta_Ut(raw_data, soc_list, ocv_list, r0, r1, c1):
    '''计算Delta_Ut'''
    r0, r1, c1 = r0.item(), r1.item(), c1.item()
    ocv_soc = np.interp(
        raw_data['soc'].to_numpy(),
        soc_list.ravel(),
        ocv_list.ravel()
    )
    current = -raw_data['Current'].to_numpy()
    dt = np.diff(raw_data['Time'].to_numpy())
    Up = np.zeros_like(current)
    for k, alpha in enumerate(np.exp(-dt / (r1 * c1)), start=1):
        Up[k] = alpha * Up[k - 1] + (1 - alpha) * r1 * current[k - 1]
    Ut = ocv_soc - r0 * current - Up
    Delta_Ut = raw_data['Voltage'] - Ut
    # print(Delta_Ut.head())

    return Delta_Ut

def data_normalize(data, *, stats=None):
    """使用提供的训练统计量标准化，默认从当前数据计算统计量。"""
    features = data[FEATURE_COLS]
    if stats is None:
        stats = pd.DataFrame({'mean': features.mean(), 'std': features.std().replace(0, 1)})
    norm_data = data.copy()
    norm_data[FEATURE_COLS] = (features - stats['mean']) / stats['std']
    norm_data.attrs['normalization_stats'] = stats.to_dict()

    return norm_data

class Delta_Ut_Dataset(Dataset):
    """在一个连续片段内生成滑动窗口，标签取窗口末点。"""

    def __init__(self, features, Delta_Ut, win_size):
        self.win_size = win_size
        self.features = torch.from_numpy(features.to_numpy(dtype='float32'))
        self.Delta_Ut = torch.from_numpy(Delta_Ut.to_numpy(dtype='float32'))

    def __len__(self):
        return max(0, len(self.features) - self.win_size + 1)

    def __getitem__(self, idx):
        start_idx = idx
        end_idx = start_idx + self.win_size
        
        return self.features[start_idx:end_idx], self.Delta_Ut[end_idx - 1:end_idx]

# def concat_data(filenames, *, stats=None):
#     """按文件和时间切段，统一标准化后在各片段内生成窗口。"""
#     frames = []
#     for file_id, filename in enumerate(filenames):
#         frame = pd.read_csv(DATA_DIR / filename, usecols=['Time', *FEATURE_COLS, 'soc'])
#         dt = frame['Time'].diff()
#         # 相邻时间差在 (0, 0.2] 秒内时沿用当前片段。
#         frame['segment'] = (~dt.between(0, 0.2, inclusive='right')).cumsum()
#         segment_size = frame.groupby('segment')['Time'].transform('size')
#         eligible = frame.loc[segment_size >= WIN_SIZE]
#         if not eligible.empty:
#             frames.append(eligible.assign(file_id=file_id))

#     if not frames:
#         raise ValueError(f'数据文件中没有至少 {WIN_SIZE} 个采样点的连续片段')

#     combined = pd.concat(frames, ignore_index=True)
#     norm_data = data_normalize(combined, stats=stats)

#     datasets = []
#     for _, segment in norm_data.groupby(['file_id', 'segment'], sort=False):
#         datasets.append(SOCDataset(segment[FEATURE_COLS], segment['soc'], WIN_SIZE))

#     dataset = ConcatDataset(datasets)
#     dataset.normalization_stats = norm_data.attrs['normalization_stats']

#     return dataset
