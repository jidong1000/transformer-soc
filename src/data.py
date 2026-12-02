import pandas as pd
from torch.utils.data import Dataset
import torch
from config import *

'''
对数据进行标准化处理
'''
def data_normalize(data, reference_data=None):
    reference_features = (data if reference_data is None else reference_data)[FEATURE_COLS]
    mean = reference_features.mean()
    std = reference_features.std().replace(0, 1)
    # 保留其他列的信息
    norm_data = data.copy()
    norm_data[FEATURE_COLS] = (data[FEATURE_COLS] - mean) / std

    return norm_data

'''
构造数据集类
'''
class SOCDataset(Dataset):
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

if __name__ == "__main__":
    raw_train_data = pd.read_csv(DATA_DIR / '25degC_UDDS.csv')
    norm_data = data_normalize(raw_train_data)
    datasets = SOCDataset(norm_data[FEATURE_COLS], norm_data['soc'], WIN_SIZE)
    # print(datasets[0])
