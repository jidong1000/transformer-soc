import torch 
from torch import nn
from config import *

class Transformer(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, dim_feedforward, dropout, max_len, fusion=None):
        super().__init__()
        self.max_len = max_len
        self.candidate_idx = CANDIDATE_IDX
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

        self.fusion = fusion
        # 如果是可学习权重，启用打分头
        if fusion == 'learned':
            score_linear = nn.Linear(d_model, 1, bias=False)
            nn.init.zeros_(score_linear.weight)
            # 打分头由一个线性层和一个softmax组成
            self.score_head = nn.Sequential(score_linear, nn.Softmax(dim=1))
        # 输出层
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x):
        L = x.shape[1]

        input_proj = self.input_proj(x)
        pos_embedding = self.pos_embedding[:, :L, :] + input_proj
        encode = self.encoder(pos_embedding)

        if self.fusion is None:
            y = self.linear(encode[:, -1, :])
            return y

        candidate_hidden = encode[:, self.candidate_idx, :]

        if self.fusion == 'learned':
            weights = self.score_head(candidate_hidden)
            fused_hidden = (candidate_hidden * weights).sum(dim=1)
        else:
            fused_hidden = candidate_hidden.mean(dim=1)
        y = self.linear(fused_hidden)

        return y