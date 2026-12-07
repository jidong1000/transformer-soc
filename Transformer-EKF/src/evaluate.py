from math import sqrt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from config import *
from data import concat_data
from model import Transformer

def evaluate(model, datasets, device='cuda'):
    model.to(device)
    model.eval()

    dataloader = DataLoader(datasets, BATCH_SIZE, shuffle=False)

    squared_error_sum = 0.0
    ecm_squared_error_sum = 0.0
    abs_error_sum = 0.0
    max_abs_error = 0.0

    with torch.inference_mode():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)

            error = y_pred - y
            abs_error = error.abs()

            squared_error_sum += error.square().sum().item()
            ecm_squared_error_sum += y.square().sum().item()
            abs_error_sum += abs_error.sum().item()
            max_abs_error = max(max_abs_error, abs_error.max().item())

    mse = squared_error_sum / len(datasets)

    return {
        'mse': mse,
        'mae': abs_error_sum / len(datasets),
        'rmse': sqrt(mse),
        'ecm_rmse': sqrt(ecm_squared_error_sum / len(datasets)),
        'max_error': max_abs_error,
    }

if __name__ == "__main__":
    device = 'cuda'
    model_path = DRIVE_MODEL_PATH
    if not model_path.is_file():
        raise SystemExit(f'未找到 {model_path.name}，请先运行 train.py。')
    stats = pd.read_json(model_path.with_suffix('.norm.json'), precise_float=True).loc[FEATURE_COLS]

    model = Transformer(
        input_size=len(FEATURE_COLS),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=WIN_SIZE
    )

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    mv_per_volt = 1000
    for filename in TEST_FILES:
        dataset = concat_data([filename], stats=stats)

        metrics = evaluate(model, dataset, device=device)

        print(f'{filename}, windows: {len(dataset)}')
        print(f"MSE: {metrics['mse'] * mv_per_volt**2:.3f} mV^2")
        for name in ('mae', 'rmse', 'max_error'):
            print(f'{name.upper()}: {metrics[name] * mv_per_volt:.3f} mV')
        print(f"ECM RMSE: {metrics['ecm_rmse'] * mv_per_volt:.3f} mV")
