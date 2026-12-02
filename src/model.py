import torch 
from torch import nn

class Transformer(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, dim_feedforward, dropout, max_len):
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
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x):
        B, L, F = x.shape

        if L > self.max_len:
            raise ValueError("Sequence length exceeds max_len")

        input_proj = self.input_proj(x)
        pos_embedding = self.pos_embedding[:, :L, :] + input_proj
        encode = self.encoder(pos_embedding)
        # 对于sequence-to-one，只需要取最后一个时间步
        y = self.linear(encode[:, -1, :])

        return y