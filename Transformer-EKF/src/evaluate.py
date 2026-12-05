from math import sqrt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from config import *
from data import Delta_Ut_Dataset, data_normalize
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
            max_abs_error = max(max_abs_error, abs_error.max().item())

    mse = squared_error_sum / len(datasets)

    return {
        'mse': mse,
        'mae': abs_error_sum / len(datasets),
        'rmse': sqrt(mse),
        'max_error': max_abs_error,
    }

if __name__ == "__main__":
    device = 'cuda'
    model_path = MODELS_DIR / 'soc_transformer_Ut.pt'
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

    raw_data = pd.read_csv(DATA_DIR / '25degC_HPPC.csv')
    norm_data = data_normalize(raw_data, stats=stats)
    datasets = Delta_Ut_Dataset(norm_data[FEATURE_COLS], norm_data['Delta_Ut'], WIN_SIZE)

    metrics = evaluate(model, datasets, device=device)
    print(f'25degC_HPPC.csv, windows: {len(datasets)}')
    mv_per_volt = 1000
    print(f"MSE: {metrics['mse'] * mv_per_volt**2:.3f} mV²")
    for name in ('mae', 'rmse', 'max_error'):
        print(f'{name.upper()}: {metrics[name] * mv_per_volt:.3f} mV')
