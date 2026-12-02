import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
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
    raw_train_data = pd.read_csv(DATA_DIR / '25degC_UDDS.csv')
    norm_data = data_normalize(raw_train_data)
    datasets = SOCDataset(norm_data[FEATURE_COLS], norm_data['soc'], WIN_SIZE)
    # 加载模型
    model = Transformer(
        input_size=len(FEATURE_COLS),
        d_model=32, 
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.1,
        max_len=WIN_SIZE
    )
    # 训练
    train(model, datasets, device='cuda')

    save_path = MODELS_DIR / "soc_transformer.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)