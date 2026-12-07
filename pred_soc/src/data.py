import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset
from config import DATA_DIR, FEATURE_COLS, MAX_SAMPLE_GAP, WIN_SIZE


def data_normalize(data, *, stats=None):
    """使用提供的训练统计量标准化，默认从当前数据计算统计量。"""
    features = data[FEATURE_COLS]
    if stats is None:
        stats = pd.DataFrame({'mean': features.mean(), 'std': features.std().replace(0, 1)})
    norm_data = data.copy()
    norm_data[FEATURE_COLS] = (features - stats['mean']) / stats['std']
    norm_data.attrs['normalization_stats'] = stats.to_dict()
    return norm_data


class SOCDataset(Dataset):
    """在一个连续片段内生成滑动窗口，标签取窗口末点。"""

    def __init__(self, features, soc, win_size):
        self.win_size = win_size
        self.features = torch.from_numpy(features.to_numpy(dtype='float32'))
        self.soc = torch.from_numpy(soc.to_numpy(dtype='float32'))

    def __len__(self):
        return max(0, len(self.features) - self.win_size + 1)

    def __getitem__(self, idx):
        start_idx = idx
        end_idx = start_idx + self.win_size
        
        return self.features[start_idx:end_idx], self.soc[end_idx - 1:end_idx]


def concat_data(filenames, *, stats=None):
    """按文件和采样时间切窗，使用统一的特征标准化参数。"""
    segments = []
    for filename in filenames:
        frame = pd.read_csv(
            DATA_DIR / filename,
            usecols=['Time', *FEATURE_COLS, 'soc'],
        )
        dt = frame['Time'].diff()
        segment_ids = (~dt.between(0, MAX_SAMPLE_GAP, inclusive='right')).cumsum()
        segments.extend(
            segment for _, segment in frame.groupby(segment_ids, sort=False)
            if len(segment) >= WIN_SIZE
        )

    if not segments:
        raise ValueError(f'数据文件中没有至少 {WIN_SIZE} 个采样点的连续片段')

    combined = pd.concat(segments, keys=range(len(segments)))
    normalized = data_normalize(combined, stats=stats)
    dataset = ConcatDataset([
        SOCDataset(segment[FEATURE_COLS], segment['soc'], WIN_SIZE)
        for _, segment in normalized.groupby(level=0, sort=False)
    ])
    dataset.normalization_stats = normalized.attrs['normalization_stats']
    return dataset
