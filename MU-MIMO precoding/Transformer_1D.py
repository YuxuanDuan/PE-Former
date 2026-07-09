import math
import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, feat_size, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(feat_size))
        self.b = nn.Parameter(torch.zeros(feat_size))
        self.eps = eps

    def forward(self, x):
        # shape of x: (b, s, d)
        # where b is batch size, s is the length of input sequence, d is the feature dimension

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        # shape of mean and std: (b, s, 1)

        return self.w * (x - mean) / (std + self.eps) + self.b


class Attention(nn.Module):
    def __init__(self, J_in , N, num_head):
        super().__init__()
        self.w_q = nn.Linear(N * J_in, N * num_head)
        self.w_k = nn.Linear(N * J_in, N * num_head)
        self.w_v = nn.Linear(N * J_in, N * num_head)
        self.w_o = nn.Linear(N * num_head, N * J_in)

        # if num_head > J_in * N:
        #     num_head = J_in * N
        # nn.init.xavier_normal_(self.w_q.weight)
        # nn.init.xavier_normal_(self.w_k.weight)
        # nn.init.xavier_normal_(self.w_v.weight)
        self.num_head = num_head
        self.N = N
        self.J_in = J_in
        # self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        bs, K, d_model = x.shape
        assert d_model == self.N * self.J_in

        query = self.w_q(x)
        key = self.w_k(x)
        value = self.w_v(x)

        query = query.reshape(bs, K, -1, self.num_head).permute(0, 3, 1, 2)
        key = key.reshape(bs, K, -1, self.num_head).permute(0, 3, 1, 2)
        value = value.reshape(bs, K, -1, self.num_head).permute(0, 3, 1, 2)

        attention_score = (query.matmul(key.transpose(-1, -2)) / math.sqrt(self.N))
        x = attention_score.matmul(value)

        x = x.permute(0, 2, 3, 1).reshape(bs, K, -1)
        x = self.w_o(x)
        return x


class FFN_v2(nn.Module):
    def __init__(self, J_in, J_out, N):
        super().__init__()
        self.w1 = nn.Linear(J_in * N, J_out * N)
        self.w2 = nn.Linear(J_out * N, J_out * N)
        self.activation = nn.Tanh()

    def forward(self, x):
        return self.w2(self.activation(self.w1(x)))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


class OneDimension_Transformer(nn.Module):
    def __init__(self, channel_list, N, num_head=None,is_position=False):
        '''
        channel_list is the number of heads; N is the number of BS antennas
        '''
        super().__init__()
        self.layers = nn.ModuleList([
            Transformer_layer_v2(N, channel_list[i], channel_list[i + 1]
                                 , num_head = channel_list[i] if num_head is None else num_head
                                 , is_last_layer=(i == len(channel_list) - 2))
            for i in range(len(channel_list) - 1)
        ])
        self.N = N
        self.is_position = is_position
        self.position = PositionalEncoding(2*N,dropout=0)

    def forward(self, x, mask=None):
        bs, K,S,M, _ = x.shape
        # x = x.transpose(-1,-2)
        x = x.reshape(bs, K, -1)
        if self.is_position:
            x = self.position(x)
        for layer in self.layers:
            x = layer(x)
        if mask == None:
            x = x.reshape(bs, K, S,M, 2).permute(0,3,1,2,4)
        else:
            raise NotImplementedError
        return x


class Transformer_layer_v2(nn.Module):
    def __init__(self, N, J_in, J_out, num_head, is_last_layer=False):
        super().__init__()
        self.attention = Attention(J_in, N, num_head)
        self.ffn = FFN_v2(2 * J_in, J_out, N)
        self.norm_1 = LayerNorm(2 * J_in * N)
        self.norm_2 = LayerNorm(J_out * N)
        self.activation = nn.Tanh()
        self.is_last_layer = is_last_layer

    def forward(self, x):
        x = torch.concat([x, self.attention(x)], dim=-1)
        # x = x + self.attention(x)
        x = self.norm_1(x)
        x = self.ffn(x)
        x = self.norm_2(x)
        # if not self.is_last_layer:
        #     # x = self.activation(x)
        #     power = torch.pow(x, 2).sum([-2,-3], keepdim=True)
        #     x = x / torch.sqrt(power)

        return x


if __name__ == '__main__':
    M = 16
    K = 4
    S = 2
    BS = 1
    dummy_input = torch.randn(BS,K,S,M,2)
    model = OneDimension_Transformer([2,32,32,32,2],S*M,32)
    out = model(dummy_input)
    print(out.shape)
