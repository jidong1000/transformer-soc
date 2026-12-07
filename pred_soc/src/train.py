import json
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from config import *
from data import *
from model import Transformer

def train(model, datasets, device='cuda'):
    model.to(device)
    model.train()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    dataloader = DataLoader(datasets, BATCH_SIZE, shuffle=True)

    run_name = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    with SummaryWriter(log_dir=str(RUNS_DIR / run_name)) as writer:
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

if __name__ == '__main__':
    # 加载数据集
    train_files = [
        '25degC_UDDS.csv',
        '-10degC_HPPC.csv',
        '0degC_HPPC.csv',
        '10degC_HPPC.csv'
    ]
    datasets = concat_data(train_files)
    # 加载模型
    model = Transformer(
        input_size=len(FEATURE_COLS),
        d_model=D_MODEL, 
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=WIN_SIZE
    )
    # 训练
    train(model, datasets, device='cuda')

    save_path = MODELS_DIR / "soc_transformer_advanced.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stats_json = json.dumps(datasets.normalization_stats, indent=2, allow_nan=False)
    torch.save(model.state_dict(), save_path)
    save_path.with_suffix('.norm.json').write_text(stats_json + '\n', encoding='utf-8')
