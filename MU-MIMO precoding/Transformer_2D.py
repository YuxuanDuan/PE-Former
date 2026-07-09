import torch
from torch import nn
import math


class Self_Attention_Module(nn.Module):
    def __init__(self, in_channel, media_channel=None, is_softmax=True):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        if media_channel:
            ini = torch.sqrt(torch.FloatTensor([1/ in_channel/media_channel]))
            self.Wq = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wk = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wv = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wo = nn.Parameter(torch.randn([media_channel, in_channel], requires_grad=True) * 2 * ini - ini)

        self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1,is_softmax=False):
        att_score = torch.matmul(q, k)
        # att_score = att_score / (att_score.std(-1,keepdim=True) + 1e-16)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def forward(self, q, k, v,mask):
        dim = k.dim()
        assert id(q) == id(k) and id(k) == id(v), "q,k,v should be all the same!"

        if self.media_channel:
            q = q.matmul(self.Wq)
            k = k.matmul(self.Wk)
            v = v.matmul(self.Wv)

        if mask is not None:
            q = q * mask
            k = k * mask
            v = v * mask

        order = list(range(dim))
        # 将通道维放在第1维 第0维是BS
        new_order = [order[0]] + [order[-1]] + order[1:-1]
        q = q.permute(new_order)
        k = k.permute(new_order).transpose(-1,-2 )
        v = v.permute(new_order)

        out = self.cal_attention(q, k, v, n_feature=q.shape[-1], is_softmax=self.is_softmax)
        re_order = [order[0]] + order[2:] + [order[1]]
        out = out.permute(re_order)
        if self.media_channel:
            out = out.matmul(self.Wo)
        return out


class Cross_Attention_Module(nn.Module):
    def __init__(self, q_in_channel, k_in_channel, media_channel=None, is_softmax=True):
        '''
        This module calculates cross-attention.
        In: Q: a 4D-tensor with shape(BS,M,df,J), df is the number of query and should be either 1 or M.
        In: K: a 4D-tensor with shape(BS,M,M,J).
        Out: Y: a 4D-tensor with shape (BS,M,1,J)
        '''
        super().__init__()
        if media_channel:
            ini = torch.sqrt(torch.FloatTensor([0.5 / q_in_channel / media_channel]))
            self.Wq = nn.Parameter(torch.rand([q_in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wk = nn.Parameter(torch.rand([k_in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wv = nn.Parameter(torch.rand([k_in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wo = nn.Parameter(torch.rand([media_channel, q_in_channel], requires_grad=True) * 2 * ini - ini)

        self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1, is_softmax=False):
        att_score = torch.matmul(q, k) / math.sqrt(n_feature)
        att_score = att_score / (att_score.std(-1, keepdim=True) + 1e-16)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def check_pad_feature(self, q, k):
        if q.shape[-2] == k.shape[-2]:
            return q
        elif q.shape[-2] == 1:
            return torch.concat([q] * k.shape[-2], dim=-2)
        else:
            raise TypeError("the feature of query should be the same of key or equal 1!")

    def forward(self, q, k, v):
        assert id(v) == id(k), 'Value and Key should be the same in Cross-Attention!'
        q = self.check_pad_feature(q, k)

        if self.media_channel:
            q = q.matmul(self.Wq)
            k = k.matmul(self.Wk)
            v = v.matmul(self.Wv)
        q = q.permute(0, 3, 1, 2)
        k = k.permute(0, 3, 1, 2).transpose(-1, -2)
        v = v.permute(0, 3, 1, 2)

        out = self.cal_attention(q, k, v, n_feature=q.shape[-2], is_softmax=self.is_softmax)
        out = out.permute(0, 2, 3, 1)
        if self.media_channel:
            out = out.matmul(self.Wo)
        return out


class LayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1,requires_grad=True))
        # self.eps = 1e-16

    def forward(self, x):
        mean = x.mean(-2, keepdim=True)
        std = x.std(-2, keepdim=True)
        eps = 1e-16
        return self.w * (x - mean) / (std+eps)

class FFN(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer):
        '''

        In: a tensor with shape (BS,M,1,J)
        Out: a tensor with shape (BS,M,1,J)
        '''
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([6/(in_channel + out_channel)]))
        self.S1 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.S2 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.S3 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        # self.S4 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.is_last_layer = is_last_layer
        self.activation = nn.Tanh()
        self.layer_norm = LayerNorm()

    def forward(self, Sig,mask=None):
        # Input Sig shape (BS,M,M,J)
        Sig1 = torch.matmul(Sig, self.S1)
        # 下面三行可以注释掉，注释掉之后就是真正的Transformer
        if mask is None:
            Sig2 = torch.mean(Sig, dim=-2, keepdim=True).matmul(self.S2)
            Sig3 = torch.mean(Sig, dim=-3, keepdim=True).matmul(self.S3)
        else:
            Sig2 = (torch.sum(Sig,dim=-2, keepdim=True) /(mask.sum(dim=-2,keepdim=True) + 1e-9)).matmul(self.S2)
            Sig3 = (torch.sum(Sig,dim=-3, keepdim=True) /(mask.sum(dim=-3,keepdim=True) + 1e-9)).matmul(self.S3)
        # Sig4 = torch.mean(Sig, dim=3, keepdim=True).matmul(self.S4)
        Sig = Sig1 + Sig2 + Sig3
        if not self.is_last_layer:
            Sig = self.activation(Sig)
        # normalize
        Sig_sum = torch.sum(torch.square(Sig),dim=[1,2,3],keepdim=True)
        Sig = Sig / torch.sqrt(Sig_sum)
        return Sig



class Transformer_2D_layer(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel=None, is_softmax=True):
        super().__init__()
        self.self_att= Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn = FFN(2 * in_channel, out_channel, is_last_layer)


    def forward(self, H,mask):
        H_1= self.self_att(H,H,H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        if mask  is not None:
            H = H * mask

        return H


class Transformer_2D(nn.Module):
    def __init__(self, channel_list, dk_ratio=None, is_softmax=False):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [Transformer_2D_layer(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                           is_last_layer=(i == len(channel_list) - 2),
                           media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H,mask=None):
        B,K,S,M,_ = H.shape
        H = H.reshape(B,K*S,M,-1)
        if mask is not None:
            mask = mask.reshape(B,K*S,M,1)
        for i_layer in range(len(self.channel_list)-1):
            # shape (BS,K,S,M,J)
            H = self.decoder_layers[i_layer](H,mask)
        H = H.reshape(B,K,S,M,-1)
        return H.permute(0,3,1,2,4)


class TwoD_Gformer_layer(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel=None, is_softmax=True):
        super().__init__()
        self.self_att= Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn = FFN(2 * in_channel, out_channel, is_last_layer)


    def forward(self, H,mask):
        H_1= self.self_att(H,H,H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        if mask  is not None:
            H = H * mask

        return H

class TwoD_Gformer(nn.Module):
    def __init__(self, channel_list, dk_ratio=None, is_softmax=False):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [TwoD_Gformer_layer(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                           is_last_layer=(i == len(channel_list) - 2),
                           media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H,mask=None):
        B,K,S,M,_ = H.shape
        H = H.reshape(B,K,S*M,-1)
        if mask is not None:
            mask = mask.reshape(B,K,S*M,1)
        for i_layer in range(len(self.channel_list)-1):
            # shape (BS,K,S,M,J)
            H = self.decoder_layers[i_layer](H,mask)
        H = H.reshape(B,K,S,M,-1)
        return H.permute(0,3,1,2,4)




class TwoD_Gformer_layer_v2(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel=None, is_softmax=True):
        super().__init__()
        self.self_att= Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn = FFN(2 * in_channel, out_channel, is_last_layer)


    def forward(self, H,mask):
        H_1= self.self_att(H,H,H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        if mask  is not None:
            H = H * mask

        return H

class TwoD_Gformer_v2(nn.Module):
    # v2 是把用户流弄到通道维度
    def __init__(self, S,channel_list, dk_ratio=None, is_softmax=False):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [TwoD_Gformer_layer_v2(in_channel=channel_list[i]*S,
                           out_channel=channel_list[i + 1]*S,
                           is_last_layer=(i == len(channel_list) - 2),
                           media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H,mask=None):
        B,K,S,M,J = H.shape
        H = H.transpose(2,3).reshape(B,K,M,S*J)
        for i_layer in range(len(self.channel_list)-1):
            H = self.decoder_layers[i_layer](H,mask)
        H = H.reshape(B,K,M,S,-1).permute(0,2,1,3,4)
        return H


if __name__ == '__main__':
    M = 16
    K = 4
    S = 2
    BS = 1
    dummy_input = torch.randn(BS,K,S,M,2)
    model = TwoD_Gformer_v2(S,[2,32,32,32,2],dk_ratio=1.0)
    out = model(dummy_input)
    print(out.shape)