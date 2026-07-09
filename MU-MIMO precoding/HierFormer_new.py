import torch
from torch import nn
import math


class Self_Attention_Module(nn.Module):
    def __init__(self, num_head,in_channel,N, is_softmax=False):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        self.N = N
        self.head = num_head
        ini = torch.FloatTensor([1 / N / in_channel])
        # ini = torch.FloatTensor([6/(N*in_channel + N*num_head)])
        self.Wq = nn.Parameter(torch.randn([N*in_channel, N*num_head],requires_grad=True) * 2 *ini - ini)
        self.Wk = nn.Parameter(torch.randn([N*in_channel, N*num_head],requires_grad=True) * 2 *ini - ini)
        self.Wv = nn.Parameter(torch.randn([N*in_channel, N*num_head],requires_grad=True) * 2 *ini - ini)
        self.Wo = nn.Parameter(torch.randn([N*num_head, N*in_channel],requires_grad=True) * 2 *ini - ini)

        # self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1,is_softmax=False):
        att_score = torch.matmul(q, k)
        # att_score = att_score / (att_score.std(-1,keepdim=True) + 1e-16)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def forward(self, q, k, v,mask):
        dim = q.dim()
        BS,TOKEN,*_= q.shape
        q = q.matmul(self.Wq)
        k = k.matmul(self.Wk)
        v = v.matmul(self.Wv)

        if dim == 3:
            if mask is not None:
                q = (q.reshape(BS,TOKEN,self.N,self.head)*mask).permute(0,3,1,2)
                k = (k.reshape(BS,TOKEN,self.N,self.head)*mask).permute(0,3,1,2)
                v = (v.reshape(BS,TOKEN,self.N,self.head)*mask).permute(0,3,1,2)
            else:
                q = q.reshape(BS, TOKEN, self.N, self.head).permute(0, 3, 1, 2)
                k = k.reshape(BS, TOKEN, self.N, self.head).permute(0, 3, 1, 2)
                v = v.reshape(BS, TOKEN, self.N, self.head).permute(0, 3, 1, 2)
        elif dim == 4:
            if mask is not None:
                q = (q.reshape(BS,TOKEN,-1,self.N,self.head)*mask).permute(0,4,1,2,3)
                k = (k.reshape(BS,TOKEN,-1,self.N,self.head)*mask).permute(0,4,1,2,3)
                v = (v.reshape(BS,TOKEN,-1,self.N,self.head)*mask).permute(0,4,1,2,3)
            else:
                q = q.reshape(BS, TOKEN, -1, self.N, self.head).permute(0, 4, 1, 2, 3)
                k = k.reshape(BS, TOKEN, -1, self.N, self.head).permute(0, 4, 1, 2, 3)
                v = v.reshape(BS, TOKEN, -1, self.N, self.head).permute(0, 4, 1, 2, 3)
        else:
            raise NotImplementedError

        out = self.cal_attention(q, k.transpose(-1,-2), v, n_feature=q.shape[-1], is_softmax=self.is_softmax)
        if dim == 3:
            out = out.permute(0,2,3,1)
            if mask is not None:
                out = out * mask
            out = out.reshape(BS,TOKEN,self.N*self.head)
        elif dim == 4:
            out = out.permute(0,2,3,4,1)
            if mask is not None:
                out = out * mask
            out = out.reshape(BS,TOKEN,-1,self.N*self.head)
        out = out.matmul(self.Wo)


        return out

class LayerNorm(nn.Module):
    def __init__(self,n_feature):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n_feature,requires_grad=True))
        self.b = nn.Parameter(torch.zeros(n_feature,requires_grad=True))
        # self.eps = 1e-16

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        eps = 1e-16
        return self.w * (x - mean) / (std+eps) + self.b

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
        self.layer_norm = LayerNorm(out_channel)

    def forward(self, Sig,mask=None):
        if mask is not None:
            Sig = Sig * mask
        Sig1 = torch.matmul(Sig, self.S1)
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
        # Sig_sum = torch.sum(torch.square(Sig), dim=[1,2,3], keepdim=True)
        # Sig = Sig / torch.sqrt(Sig_sum)


        return Sig



class HierFormer_layer(nn.Module):
    def __init__(self, in_channel,out_channel, num_head,N,is_last_layer, is_softmax=False):
        super().__init__()
        self.self_att_small = Self_Attention_Module(num_head,in_channel,N, is_softmax)
        self.self_att_large = Self_Attention_Module(num_head,in_channel,N, is_softmax)
        self.ffn_small = FFN(2* in_channel*N,  in_channel*N, is_last_layer)
        self.ffn_large = FFN(3 * in_channel*N, out_channel*N, is_last_layer)
        self.in_channel = in_channel
        self.N = N

    def forward(self, H,mask):
        # H shape (BS, K,S,MJ)
        BS, K,S,_ = H.shape
        if mask  is not None:
            mask_ffn = torch.concat([mask.reshape(BS,K,S,-1)] * self.in_channel*3,dim=-1 )
            mask_reshape = mask.reshape(BS,K*S,self.N,1)

        else:
            mask_reshape = None
            mask_ffn = None


        H_1 = self.self_att_small(H,H,H,mask)
        # H_1 = self.ffn_small(torch.concat([H,H_1],dim=-1),mask_ffn)
        if mask  is not None:
            H_1 = (H_1.reshape(BS,K,S,self.N,-1) * mask).reshape(BS,K,S,-1)

        H_re = H.reshape(BS, K*S, -1)
        H_2 = self.self_att_large(H_re,H_re,H_re,mask_reshape).reshape(BS,K,S,-1)
        H = self.ffn_large(torch.concat([H, H_1,H_2],dim=-1),mask_ffn)

        H_re = H.reshape(BS, K, S, self.N,-1)
        H_power = torch.sum(torch.square(H_re), dim=[1,2,3], keepdim=True)
        H = (H_re / torch.sqrt(H_power)).reshape(BS,K,S,-1)


        if mask  is not None:
            H = (H.reshape(BS,K,S,self.N,-1) * mask).reshape(BS,K,S,-1)
        return H


class HierFormer(nn.Module):
    def __init__(self, channel_list,N,num_head=None,is_softmax=False):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [HierFormer_layer(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                            num_head=num_head if num_head is not None else channel_list[i],
                            N= N,
                           is_last_layer=(i == len(channel_list) - 2),
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H,mask=None):
        B,K,S,M,_ = H.shape
        H = H.reshape(B,K,S,-1) #(B,K,S,2M)
        mask = mask.unsqueeze(-1) if mask is not None else None
        for i_layer in range(len(self.channel_list)-1):
            # shape (BS,K,S,M,J)
            H = self.decoder_layers[i_layer](H,mask)
        H = H.reshape(B,K,S,M,-1) #(B,K,S,M,2)
        return H.permute(0,3,1,2,4)



if __name__ == '__main__':
    M = 16
    K = 4
    S = 2
    BS = 1
    dummy_input = torch.randn(BS,K,S,M,2)
    mask = torch.ones(BS,K,S,M)
    model = HierFormer([2,32,32,32,2],M)
    out = model(dummy_input,mask)
    print(out.shape)