import torch
from fontTools.t1Lib import ND_values
from torch import nn
import math


class Self_Attention_Module(nn.Module):
    def __init__(self, in_channel, media_channel, is_softmax=False):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([0.5/ in_channel/media_channel]))
        self.Wq = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wk = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wv = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wo = nn.Parameter(torch.randn([media_channel, in_channel], requires_grad=True) * 2 * ini - ini)

        self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1,is_softmax=False):
        att_score = torch.matmul(q, k) / torch.sqrt(n_feature)
        # att_score = att_score / (att_score.std(-1,keepdim=True) + 1e-16)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def forward(self, H,mask):
        dim = H.dim()

        q = H.matmul(self.Wq)
        k = H.matmul(self.Wk)
        v = H.matmul(self.Wv)

        if mask is not None:
            q = q * mask
            k = k * mask
            v = v * mask

        order = list(range(dim))
        # 将通道维放在第1维 第0维是BS
        new_order = [order[0]] + [order[-1]] + order[1:-1]
        q = q.permute(new_order)
        k = k.permute(new_order).transpose(-1,-2)
        v = v.permute(new_order)

        if mask is not None:
            N_valid = mask.sum(-2,keepdim=True)[:,0,0,0,0,0].reshape(-1,1,1,1,1,1)
        else:
            N_valid = torch.tensor([q.shape[-1]],device=q.device)
        out = self.cal_attention(q, k, v, n_feature=N_valid, is_softmax=self.is_softmax)
        re_order = [order[0]] + order[2:] + [order[1]]
        out = out.permute(re_order)
        if self.media_channel:
            out = out.matmul(self.Wo)
        if mask is not None:
            out = out * mask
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
        self.ParamList = nn.ParameterList()
        for i in range(6):
            self.ParamList.append(nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini))

        self.in_channel = in_channel
        self.out_channel = out_channel
        self.is_last_layer = is_last_layer
        self.activation = nn.Tanh()
        self.layer_norm = LayerNorm()

    def forward(self, Sig,mask):
        # Input Sig shape (BS,M,M,J)
        Sig_up = torch.matmul(Sig, self.ParamList[0])
        if mask is None:
            for i in range(1,Sig.dim()-1):
                Sig_up += torch.mean(Sig, dim=-(i+1), keepdim=True).matmul(self.ParamList[i])
        else:
            for i in range(1,Sig.dim()-1):
                Sig_up += (torch.sum(Sig,dim=-(i+1), keepdim=True) /(mask.sum(dim=-(i+1),keepdim=True) + 1e-9)).matmul(self.ParamList[i])
        Sig = Sig_up
        if not self.is_last_layer:
            Sig = self.activation(Sig)
        # normalize
        Sig_sum = torch.sum(torch.square(Sig),dim=[x for x in range(1,Sig.dim()-2)],keepdim=True) ########################################
        Sig = Sig / torch.sqrt(Sig_sum)

        return Sig



class Encoder_layer_Unified(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.nested_att = Nested_ATT_sub_layer(in_channel,is_last_layer,media_channel,is_softmax)
        # self.CB_layer_v2 = CB_layer_v2(in_channel, out_channel, is_last_layer,media_channel,is_softmax)
        self.att = Self_Attention_Module(in_channel,media_channel,is_softmax)
        self.ffn = FFN(2*in_channel,out_channel,is_last_layer)

    def forward(self, H,nested, mask,num_Subset,num_Ltoken):
        if nested:
            H_1 = self.nested_att(H,mask,num_Subset,num_Ltoken)
        else:
            H_1 = self.att(H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        if mask is not None:
            H = H * mask
        return H


class Nested_ATT_sub_layer(nn.Module):
    def __init__(self, in_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.att_local = Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn_local = FFN(2* in_channel,  in_channel, is_last_layer)
        self.att_global = Self_Attention_Module(in_channel, media_channel, is_softmax)

    def forward(self, H,mask,num_Subset,num_Ltoken):
        *X_dims,_,num_F,J = H.shape
        H_1 = self.att_local(H,mask)

        H_re = H.reshape(*X_dims,num_Subset,num_Ltoken,num_F,J)
        if mask is not None:
            mask_re = mask.reshape(*X_dims,num_Subset,num_Ltoken,num_F,1)
        else:
            mask_re = None

        H_2 = self.att_global(H_re,mask_re).reshape(H.shape)

        H = self.ffn_local(torch.concat([H_1,H_2],dim=-1),mask) #论文中直接写的加，其实用的加权相加
        if mask is not None:
            H = H *mask

        return H

class Nested_ATT_sub_layer_v2(nn.Module):
    def __init__(self, in_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.att_local = Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn_local = FFN(2 * in_channel, in_channel, is_last_layer)
        self.att_global = Self_Attention_Module(in_channel, media_channel, is_softmax)

    def forward(self, H, mask):
        *X_dims, num_Subset, num_Ltoken, num_F, J = H.shape
        H_1 = self.att_local(H, mask)
        H_1 = self.ffn_local(torch.concat([H,H_1],dim=-1),mask)
        if mask is not None:
            H_1 = H_1 * mask
            mask_reshape = mask.reshape(*X_dims, num_Subset * num_Ltoken, num_F, -1)
        else:
            mask_reshape = None
        H_re = H_1.reshape(*X_dims, num_Subset * num_Ltoken, num_F, -1)
        H = self.att_global(H_re, mask_reshape).reshape(H.shape)
        # H = self.ffn_local(torch.concat([H_1, H_re], dim=-1), mask)

        if mask is not None:
            H = H * mask
        return H

class Encoder_layer_Unified_v2(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.nested_att = Nested_ATT_sub_layer_v2(in_channel,is_last_layer,media_channel,is_softmax)
        # self.CB_layer_v2 = CB_layer_v2(in_channel, out_channel, is_last_layer,media_channel,is_softmax)
        self.att = Self_Attention_Module(in_channel,media_channel,is_softmax)
        self.ffn = FFN(2*in_channel,out_channel,is_last_layer)

    def forward(self, H,nested, mask):
        if nested:
            H_1 = self.nested_att(H,mask)
        else:
            H_1 = self.att(H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        return H

# class CB_layer_v2(nn.Module):
#     def __init__(self, in_channel, out_channel, is_last_layer, media_channel=None, is_softmax=False):
#         super().__init__()
#         self.self_att = Self_Attention_Module(in_channel, media_channel, is_softmax)
#         self.ffn_large = FFN(3 * in_channel, out_channel, is_last_layer)
#         self.inner_att = Self_Attention_Module(in_channel, media_channel, is_softmax)
#
#     def forward(self,H, mask=None):
#         BS,M,_,N,J = H.shape
#         H_1 = self.self_att(H, mask)
#
#         H_re = H.reshape(BS,M,M,-1,N,J)
#         if mask is not None:
#             mask_re  = mask.reshape(BS,M,M,-1,N,1)
#         else:
#             mask_re = None
#         H_1 = self.inner_att(H,mask)
#
#
#         H = self.ffn_large(torch.concat([H, H_1,H_2], dim=-1),mask)
#         if mask is not None:
#             H = H * mask
#         return H


class UniFormer_wo_diag(nn.Module):
    def __init__(self, channel_list, dk_ratio=1.0, is_softmax=False):
        super().__init__()
        self.encoder_layers = nn.ModuleList(
            [Encoder_layer_Unified(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                           is_last_layer=(i == len(channel_list) - 2),
                           media_channel=math.ceil(channel_list[i] * dk_ratio),
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H, nested,joint,mask=None,joint_dim1=1):
        if mask is not None:
            mask = mask.unsqueeze(-1)
        *X, num_Subset, num_Ltoken, num_F, J = H.shape
        if nested:
            # H = H.transpose(1, 2)
            H = H.reshape(*X,num_Subset*num_Ltoken,num_F,J)
        else:
            num_Subset,num_Ltoken = None,None
        for i_layer in range(len(self.channel_list)-1):
            H = self.encoder_layers[i_layer](H,nested,mask=mask,num_Subset=num_Subset,num_Ltoken=num_Ltoken)
        if nested:
            H = H.reshape(*X, num_Subset,num_Ltoken,num_F,J)

        H = torch.mean(H,dim=2,keepdim=True)
        return H



class Transformer_2D_CB_layer(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.att = Self_Attention_Module(in_channel,media_channel,is_softmax)
        self.ffn = FFN(2*in_channel,out_channel,is_last_layer)

    def forward(self, H, mask):
        H_1 = self.att(H,mask)
        H = self.ffn(torch.concat([H,H_1],dim=-1),mask)
        if mask is not None:
            H = H * mask
        return H

class Transformer_2D_CB(nn.Module):
    def __init__(self, channel_list, dk_ratio=1.0, is_softmax=False):
        super().__init__()
        self.encoder_layers = nn.ModuleList(
            [Transformer_2D_CB_layer(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                           is_last_layer=(i == len(channel_list) - 2),
                           media_channel=math.ceil(channel_list[i] * dk_ratio),
                           is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H, mask=None,nested=False,joint=True,joint_dim1=1):
        if mask is not None:
            mask = mask.unsqueeze(-1)
        for i_layer in range(len(self.channel_list)-1):
            H = self.encoder_layers[i_layer](H,mask=mask)
        if joint:
            H = torch.concat([H[:,x:x+1,x:x+1,:,:,:] for x in range(H.shape[joint_dim1])],dim=1)
        return H



if __name__ == '__main__':
    N = 16
    K = 4
    M = 3
    S = 2
    BS = 10
    model = Transformer_2D_CB([2,32,32,2],1.0)
    # MISO_input = torch.randn(BS,K,N,2)
    # out = model(MISO_input,nested=False, joint=False,mask = mask)
    # print(out.shape)
    mask = torch.ones(BS,M,M,K,N)
    CB_input = torch.randn(BS,M,M,K,N,2)
    out = model(CB_input,nested=True, joint=True,mask = mask)
    print(out.shape)