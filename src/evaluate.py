from math import sqrt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from config import BATCH_SIZE, DATA_DIR, FEATURE_COLS, MODELS_DIR, WIN_SIZE
from data import SOCDataset
from model import Transformer


def evaluate(model, datasets, device='cuda'):
    model.to(device)
    model.eval()

    dataloader = DataLoader(datasets, BATCH_SIZE, shuffle=False)

    squared_error_sum = 0.0
    abs_error_sum = 0.0
    max_abs_error = 0.0

    with torch.inference_mode():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)

            error = y_pred - y
            abs_error = error.abs()

            squared_error_sum += error.square().sum().item()
            abs_error_sum += abs_error.sum().item()
            max_abs_error = max(
                max_abs_error, abs_error.max().item()
            )

    mse = squared_error_sum / len(datasets)

    return {
        "mse": mse,
        "mae": abs_error_sum / len(datasets),
        "rmse": sqrt(mse),
        "max_error": max_abs_error,
    }


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 使用训练集的均值和标准差处理测试集。
    model_path = MODELS_DIR / 'soc_transformer_advanced.pt'
    stats = pd.read_json(model_path.with_suffix('.norm.json'), precise_float=True).loc[FEATURE_COLS]

    model = Transformer(
        input_size=len(FEATURE_COLS),
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.1,
        max_len=WIN_SIZE,
    )
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    for filename in ('25degC_US06.csv', '25degC_HWFTa.csv', '25degC_HPPC.csv'):
        raw_test_data = pd.read_csv(DATA_DIR / filename)
        features = (raw_test_data[FEATURE_COLS] - stats['mean']) / stats['std']
        datasets = SOCDataset(features, raw_test_data['soc'], WIN_SIZE)
        print(f'{filename}，评估设备: {device}，样本数: {len(datasets)}')
        metrics = evaluate(model, datasets, device=device)
        for name, value in metrics.items():
            print(f'{name.upper()}: {value:.6f}')
