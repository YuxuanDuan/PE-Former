import torch
from torch import nn
import math


def cal_attention(q, k, v, n_feature=1, is_softmax=False):
    att_score = torch.matmul(q, k) / math.sqrt(n_feature)
    # att_score = att_score / (att_score.std(-1,keepdim=True) + 1e-16)
    if is_softmax:
        att_score = nn.Softmax(dim=-1)(att_score)
    return torch.matmul(att_score, v)


class GAT_ATT_Vertex(nn.Module):
    def __init__(self, in_channel, num_heads, is_softmax=False):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([1/ in_channel / in_channel]))
        self.Wq = nn.Parameter(torch.randn([in_channel, in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wk = nn.Parameter(torch.randn([in_channel, in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wv = nn.Parameter(torch.randn([in_channel, in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wo = nn.Parameter(torch.randn([in_channel, in_channel], requires_grad=True) * 2 * ini - ini)
        self.num_heads = num_heads
        self.is_softmax = is_softmax
        self.in_channel = in_channel

    def forward(self, q, k, v, mask):
        BS,_,M,_= q.shape
        q = q.matmul(self.Wq)
        k = k.matmul(self.Wk)
        v = v.matmul(self.Wv)

        if mask is not None:
            q = q * mask
            k = k * mask
            v = v * mask

        q = q.reshape(BS,1,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)
        k = k.reshape(BS,1,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)
        v = v.reshape(BS,1,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)

        out = cal_attention(q, k.transpose(-1,-2), v, is_softmax=self.is_softmax)
        out = out.permute(0,2,3,4,1).reshape(BS,1,M,-1).matmul(self.Wo)
        return out


class GAT_ATT_Edge(nn.Module):
    def __init__(self, q_in_channel, k_in_channel, num_heads, is_softmax=False):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([1/ q_in_channel / q_in_channel]))
        self.Wq = nn.Parameter(torch.randn([q_in_channel, q_in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wk = nn.Parameter(torch.randn([k_in_channel, q_in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wv = nn.Parameter(torch.randn([k_in_channel, q_in_channel], requires_grad=True) * 2 * ini - ini)
        self.Wo = nn.Parameter(torch.randn([q_in_channel, q_in_channel], requires_grad=True) * 2 * ini - ini)
        self.num_heads = num_heads
        self.is_softmax = is_softmax
        self.in_channel = q_in_channel

    def forward(self, q, k, v, mask):
        BS,_,M,_= q.shape
        q = q.matmul(self.Wq)
        k = k.matmul(self.Wk)
        v = v.matmul(self.Wv)

        if mask is not None:
            q = q * mask
            k = k * mask
            v = v * mask

        q = q.reshape(BS,1,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)
        k = k.reshape(BS,M,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)
        v = v.reshape(BS,M,M, self.in_channel// self.num_heads,self.num_heads).permute(0,4,1,2,3)

        out = cal_attention(q, k.transpose(-1,-2), v, is_softmax=self.is_softmax)
        out = out.permute(0,2,3,4,1).reshape(BS,M,M,-1).sum(dim=1,keepdim=True).matmul(self.Wo)
        return out


class FFN(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer):
        '''

        In: a tensor with shape (BS,M,1,J)
        Out: a tensor with shape (BS,M,1,J)
        '''
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([6 / (in_channel + out_channel)]))
        self.S1 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.S2 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.S3 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.S4 = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.is_last_layer = is_last_layer
        self.activation = nn.Tanh()

    def forward(self, Sig,mask=None):
        # Input Sig shape (BS,M,M,J)
        Sig_up = torch.matmul(Sig, self.S1)
        # 下面三行可以注释掉，注释掉之后就是真正的Transformer
        if mask is None:
            Sig_up += torch.mean(Sig, dim=-2, keepdim=True).matmul(self.S2)
            Sig_up += torch.mean(Sig, dim=-3, keepdim=True).matmul(self.S3)
            Sig_up += torch.mean(Sig, dim=-4, keepdim=True).matmul(self.S4)
        else:
            Sig_up += (torch.sum(Sig, dim=-2, keepdim=True)/ (mask.sum(dim=-2,keepdim=True)+1e-9)).matmul(self.S2)
            Sig_up += (torch.sum(Sig, dim=-3, keepdim=True)/ (mask.sum(dim=-3,keepdim=True)+1e-9)).matmul(self.S3)
            Sig_up += (torch.sum(Sig, dim=-4, keepdim=True)/ (mask.sum(dim=-4,keepdim=True)+1e-9)).matmul(self.S4)
        Sig = Sig_up
        if not self.is_last_layer:
            Sig = self.activation(Sig)
        # normalize
        Sig_sum = torch.sum(torch.square(Sig), dim=[1, 2, 3], keepdim=True)
        Sig = Sig / torch.sqrt(Sig_sum)
        return Sig



class GAT_layer(nn.Module):
    def __init__(self, q_in_channel, k_in_channel, out_channel, is_last_layer, num_heads, is_softmax=False):
        super().__init__()
        self.vertex = GAT_ATT_Vertex(q_in_channel, num_heads, is_softmax)
        self.edge = GAT_ATT_Edge(q_in_channel, k_in_channel, num_heads, is_softmax)
        # self.self_att_3 = Self_Attention_Module(in_channel, media_channel, is_softmax)
        # self.ffn_small = FFN(3 * in_channel,  in_channel, is_last_layer)
        self.ffn_large = FFN(3 * q_in_channel, out_channel, is_last_layer)

    def forward(self, Sig, Int, mask=None):
        # Sig shape (BS, M, 1, K,N, J)
        # Int shape (BS, M, M, K,N, J)
        BS,_,M,_ = Sig.shape
        Sig_intra = self.vertex(Sig, Sig, Sig, mask)
        Sig_inter = self.edge(Sig, Int, Int, mask)

        Sig = self.ffn_large(torch.concat([Sig_intra, Sig_inter, Sig], dim=-1))
        if mask is not None:
            pass
        else:
            pass
        return Sig

class GAT(nn.Module):
    def __init__(self, channel_list, K,N,is_softmax=False):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [GAT_layer(q_in_channel=channel_list[i] * K*N,
                      k_in_channel=2*K*N,
                      out_channel=channel_list[i + 1] * K*N,
                      is_last_layer=(i == len(channel_list) - 2),
                       num_heads=channel_list[i],
                      is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H, mask=None):
            # input (BS M M K N 2)
            BS, M, _, K, N, _ = H.shape
            H = H.reshape(BS,M,M,-1)
            if mask is not None:
                mask = mask.reshape(BS,M,M,K*N,-1)[:,0:1,:,:,:] #(BS,1,M,KN,J)
            Sig = torch.concat([H[:, x:x + 1, x:x + 1, :] for x in range(M)], dim=2) #(BS,1,M,2KN)
            for i_layer in range(len(self.channel_list) - 1):
                Sig = self.decoder_layers[i_layer](Sig, H, mask)
            V = Sig.transpose(1,2).reshape(BS,M,1,K,N,2)
            return V

if __name__ == '__main__':
    M = 3
    K = 4
    N = 16
    BS = 1
    dummy_input = torch.randn(BS, M, M, K, N, 2)
    model = GAT([2,32,32,32,2],K,N)
    out = model(dummy_input)
    print(out.shape)