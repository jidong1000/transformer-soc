from math import sqrt
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader
from config import *
from data import concat_data, continuous_segment_ids
from ekf import ekf
from model import Transformer


def evaluate(model, datasets, device='cuda'):
    model.to(device)
    model.eval()

    dataloader = DataLoader(datasets, BATCH_SIZE, shuffle=False)

    squared_error_sum = 0.0
    ecm_squared_error_sum = 0.0
    abs_error_sum = 0.0
    max_abs_error = 0.0
    predictions = []

    with torch.inference_mode():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            predictions.append(y_pred.cpu().numpy().ravel())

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
        'delta_v_windows': np.concatenate(predictions),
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
        max_len=WIN_SIZE,
        fusion=FUSION
    )

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    ocv = loadmat(DATA_DIR / 'OCV_SOC_25C_C20.mat')
    ecm = loadmat(DATA_DIR / 'ECM_1RC_25C_HPPC.mat')
    params = [ecm['R0'].item(), ecm['R1'].item(), ecm['C1'].item(), 2.9]
    # 起始SOC
    soc_0 = 0.95
    mv_per_volt = 1000
    for filename in TEST_FILES:
        dataset = concat_data([filename], stats=stats)

        metrics = evaluate(model, dataset, device=device)

        print(f'{filename}, windows: {len(dataset)}')
        print(f"MSE: {metrics['mse'] * mv_per_volt**2:.3f} mV^2")
        for name in ('mae', 'rmse', 'max_error'):
            print(f'{name.upper()}: {metrics[name] * mv_per_volt:.3f} mV')
        print(f"ECM RMSE: {metrics['ecm_rmse'] * mv_per_volt:.3f} mV")

        frame = pd.read_csv(DATA_DIR / filename)
        segment_ids = continuous_segment_ids(frame['Time'])
        window_end = frame.groupby(segment_ids, sort=False).cumcount() >= WIN_SIZE - 1
        delta_v_hat = np.zeros(len(frame))
        delta_v_hat[window_end.to_numpy()] = metrics['delta_v_windows']

        delta_t = np.diff(frame['Time'])
        current = -frame['Current'].to_numpy()
        voltage = frame['Voltage'].to_numpy()
        soc_ref = frame['soc'].to_numpy()

        for name, measured_voltage in (('EKF', voltage), ('Transformer-EKF', voltage - delta_v_hat)):
            soc_est, _ = ekf(
                delta_t, current, measured_voltage, params,
                ocv['SOC_list'], ocv['OCV_list'], soc_0,
            )
            soc_rmse = 100 * np.sqrt(np.mean((soc_est - soc_ref)**2))
            print(f'{name} SOC RMSE: {soc_rmse:.3f} pp')
