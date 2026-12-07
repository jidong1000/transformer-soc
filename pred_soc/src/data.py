import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset
from config import DATA_DIR, FEATURE_COLS, WIN_SIZE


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
    """统一标准化后，按每个文件的原始行顺序生成窗口。"""
    frames = []
    for file_id, filename in enumerate(filenames):
        frame = pd.read_csv(DATA_DIR / filename, usecols=[*FEATURE_COLS, 'soc'])
        if len(frame) >= WIN_SIZE:
            frames.append(frame.assign(file_id=file_id))

    if not frames:
        raise ValueError(f'没有至少包含 {WIN_SIZE} 行采样数据的文件')

    combined = pd.concat(frames, ignore_index=True)
    norm_data = data_normalize(combined, stats=stats)

    datasets = []
    for _, frame in norm_data.groupby('file_id', sort=False):
        datasets.append(SOCDataset(frame[FEATURE_COLS], frame['soc'], WIN_SIZE))

    dataset = ConcatDataset(datasets)
    dataset.normalization_stats = norm_data.attrs['normalization_stats']
    return dataset
