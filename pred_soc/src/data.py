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

    def __init__(self, features, soc, win_size, *, raw_current, time):
        self.win_size = win_size
        self.features = torch.from_numpy(features.to_numpy(dtype='float32', copy=True))
        self.soc = torch.from_numpy(soc.to_numpy(dtype='float32', copy=True))
        self.raw_current = torch.from_numpy(raw_current.to_numpy(dtype='float32', copy=True))
        self.time = torch.from_numpy(time.to_numpy(dtype='float64', copy=True))

    def __len__(self):
        return max(0, len(self.features) - self.win_size + 1)

    def __getitem__(self, idx):
        start_idx = idx
        end_idx = start_idx + self.win_size
        
        window = slice(start_idx, end_idx)
        x = self.features[window]
        y_end = self.soc[end_idx - 1:end_idx]
        return x, y_end, self.raw_current[window], self.time[window]


def concat_data(filenames, *, stats=None):
    """按文件和采样时间切窗，返回原始电流和采样时间。"""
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
    # Current 会被标准化，另外保留原始值供积分使用。
    combined['Current_raw'] = combined['Current']
    normalized = data_normalize(combined, stats=stats)
    dataset = ConcatDataset([
        SOCDataset(
            segment[FEATURE_COLS],
            segment['soc'],
            WIN_SIZE,
            raw_current=segment['Current_raw'],
            time=segment['Time'],
        )
        for _, segment in normalized.groupby(level=0, sort=False)
    ])
    dataset.normalization_stats = normalized.attrs['normalization_stats']
    return dataset
