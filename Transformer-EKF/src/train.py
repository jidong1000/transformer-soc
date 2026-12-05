import pandas as pd
from scipy.io import loadmat
import json
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime
from config import *
from data import *
from model import *

def train(model, datasets, device='cuda'):
    model.to(device)
    model.train()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    dataloader = DataLoader(datasets, BATCH_SIZE, shuffle=True)

    run_time = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    with SummaryWriter(log_dir=str(RUNS_DIR / run_time)) as writer:
        for epoch in range(EPOCH_NUM):
            train_loss = 0.0
            sample_count = 0
            for x, y in tqdm(dataloader, desc=f'Epoch {epoch + 1}/{EPOCH_NUM}'):
                x, y = x.to(device), y.to(device)
                # 前向传播
                y_pred = model(x)
                # 计算损失
                loss = criterion(y_pred, y)
                # 反向传播
                loss.backward()
                # 更新参数
                optimizer.step()
                # 梯度清零
                optimizer.zero_grad()

                train_loss += loss.item() * x.size(0)
                sample_count += x.size(0)
            epoch_loss = train_loss / sample_count
            writer.add_scalar('Loss/train', epoch_loss, epoch)
            writer.flush()
            tqdm.write(f'Epoch {epoch + 1}/{EPOCH_NUM}, train MSE:{epoch_loss:.6f}')

if __name__ == "__main__":
    raw_data = pd.read_csv(DATA_DIR / '25degC_UDDS.csv')
    ocv_soc_table = loadmat(DATA_DIR / 'OCV_SOC_25C_C20.mat')
    ecm_params = loadmat(DATA_DIR / 'ECM_1RC_25C_HPPC.mat')

    raw_data['Delta_Ut'] = Calculate_Delta_Ut(raw_data, ocv_soc_table['SOC_list'], ocv_soc_table['OCV_list'], ecm_params['R0'], ecm_params['R1'], ecm_params['C1'])
    norm_data = data_normalize(raw_data)
    datasets = Delta_Ut_Dataset(norm_data[FEATURE_COLS], raw_data['Delta_Ut'], WIN_SIZE)

    model = Transformer(
        input_size=len(FEATURE_COLS),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=WIN_SIZE
    )

    train(model, datasets, device='cuda')
    save_path = MODELS_DIR / "soc_transformer_Ut.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stats_json = json.dumps(norm_data.attrs['normalization_stats'], indent=2, allow_nan=False)
    torch.save(model.state_dict(), save_path)
    save_path.with_suffix('.norm.json').write_text(stats_json + '\n', encoding='utf-8')