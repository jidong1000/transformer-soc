import torch
from torch import nn

class Transformer(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, dim_feedforward,
                 dropout, max_len, fusion=None, capacity_ah=2.9):
        super().__init__()
        self.max_len = max_len
        # 输入映射，将特征数量转化为模型维度
        self.input_proj = nn.Linear(input_size, d_model)
        # 可学习位置编码，0.02是为了缩小初始位置编码，防止训练初期位置编码过度影响输入特征
        # nn.Parameter()会把这个这个Tensor注册为神经网络的可训练参数
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        # 定义单个encoder_layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        # 多层encoder_layer堆叠
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 三个候选位置共用同一个 SOC 读出层。
        self.linear = nn.Linear(d_model, 1)
        self.fusion = fusion
        self.capacity_ah = capacity_ah
        # 第 100、200、300 点对应的下标。
        self.candidate_idx = (99, 199, 299)
        if fusion == 'learned':
            self.score_head = nn.Linear(d_model, 1, bias=False)
            nn.init.zeros_(self.score_head.weight)

    def forward(self, x, current, time):
        """传入原始电流和时间时融合三个候选。"""
        seq_len = x.shape[1]

        input_proj = self.input_proj(x)
        pos_embedding = self.pos_embedding[:, :seq_len, :] + input_proj
        encode = self.encoder(pos_embedding)

        candidate_hidden = encode[:, self.candidate_idx, :]
        candidate_soc = self.linear(candidate_hidden).squeeze(-1)

        # 把第 100、200、300 点的 SOC 预测，都换算成第 300 点的 SOC 预测。
        dt = time[:, 1:] - time[:, :-1]
        avg_current = (current[:, :-1] + current[:, 1:]) / 2
        step_delta = avg_current * dt / (3600.0 * self.capacity_ah)
        idx_100, idx_200, _ = self.candidate_idx
        # 第 100 点到第 300 点的 SOC 变化。
        delta_100 = step_delta[:, idx_100:].sum(dim=1)
        # 第 200 点到第 300 点的 SOC 变化。
        delta_200 = step_delta[:, idx_200:].sum(dim=1)
        delta_300 = torch.zeros_like(delta_100)
        delta_to_end = torch.stack((delta_100, delta_200, delta_300), dim=1)
        aligned_soc = candidate_soc + delta_to_end.to(candidate_soc.dtype)

        if self.fusion == 'learned':
            scores = self.score_head(candidate_hidden).squeeze(-1)
            weights = scores.softmax(dim=1)
            return (weights * aligned_soc).sum(dim=1, keepdim=True)
        return aligned_soc.mean(dim=1, keepdim=True)
