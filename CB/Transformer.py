import torch
from torch import nn
import math


class Self_Attention_Module(nn.Module):
    def __init__(self, in_channel, media_channel=None, is_softmax=False):
        '''
        This module calculates self-attention.
        In: X: a 4D-tensor with shape(BS,M,df,J), df is the number of feature.
        Out: Y: a 4D-tensor with shape (BS,M,df,J)
        '''
        super().__init__()
        if media_channel:
            ini = torch.sqrt(torch.FloatTensor([0.5 / in_channel / media_channel]))
            self.Wq = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wk = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wv = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
            self.Wo = nn.Parameter(torch.randn([media_channel, in_channel], requires_grad=True) * 2 * ini - ini)

        self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1, is_softmax=False):
        att_score = torch.matmul(q, k) / math.sqrt(n_feature)
        # att_score = att_score / (att_score.std(-1,keepdim=True) + 1e-16)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def forward(self, q, k, v, mask):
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
        k = k.permute(new_order).transpose(-1, -2)
        v = v.permute(new_order)


        out = self.cal_attention(q, k, v, n_feature=q.shape[-1], is_softmax=self.is_softmax)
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
        self.w = nn.Parameter(torch.ones(1, requires_grad=True))
        # self.eps = 1e-16

    def forward(self, x):
        mean = x.mean(-2, keepdim=True)
        std = x.std(-2, keepdim=True)
        eps = 1e-16
        return self.w * (x - mean) / (std + eps)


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
        self.layer_norm = LayerNorm()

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

        # if mask is not None:
        #     Sig_sum = Sig_sum / (mask.sum(dim=3, keepdim=True) + 1e-9) * mask.shape[3]
        Sig = Sig / torch.sqrt(Sig_sum)
        return Sig




class CB_layer_v2(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer, media_channel=None, is_softmax=False):
        super().__init__()
        self.self_att = Self_Attention_Module(in_channel, media_channel, is_softmax)
        self.ffn_large = FFN(3 * in_channel, out_channel, is_last_layer)
        self.inner_att = Self_Attention_Module(in_channel, media_channel, is_softmax)

    def forward(self,H, mask=None):
        BS,M,_,N,J = H.shape
        H_1 = self.self_att(H, H, H, mask)

        H_re = H.reshape(BS,M,M,-1,N,J)
        if mask is not None:
            H_1  = H_1 * mask
            mask_re  = mask.reshape(BS,M,M,-1,N,1)
        else:
            mask_re = None
        H_2 = self.inner_att(H_re,H_re,H_re,mask_re).reshape(H.shape)


        H = self.ffn_large(torch.concat([H, H_1,H_2], dim=-1),mask)
        if mask is not None:
            H = H * mask
        return H

#
# class CB_Transformer(nn.Module):
#     def __init__(self, channel_list, dk_ratio=None, is_softmax=False):
#         super().__init__()
#         self.decoder_layers = nn.ModuleList(
#             [CB_layer(q_in_channel=channel_list[i],
#                       k_in_channel=2,
#                       out_channel=channel_list[i + 1],
#                       is_last_layer=(i == len(channel_list) - 2),
#                       media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
#                       is_softmax=is_softmax)
#              for i in range(len(channel_list) - 1)]
#         )
#         self.channel_list = channel_list
#
#     def forward(self, H, mask=None):
#         # input (BS M M K N 2)
#         _, M, _, K, N, _ = H.shape
#         if mask is not None:
#             mask = mask.unsqueeze(-1)
#         Sig = torch.concat([H[:, x:x + 1, x:x + 1, :, :, :] for x in range(M)], dim=1)
#         for i_layer in range(len(self.channel_list) - 1):
#             # shape (BS,M,1,K,N,J)
#             Sig = self.decoder_layers[i_layer](Sig, H, mask)
#         V = Sig.sum(2, keepdim=True)
#         return V

class PE_Former_CB(nn.Module):
    def __init__(self, channel_list, dk_ratio=None, is_softmax=False,output='diag'):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [CB_layer_v2(in_channel=channel_list[i],
                      out_channel=channel_list[i + 1],
                      is_last_layer=(i == len(channel_list) - 2),
                      media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
                      is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list
        self.output = output
        # self.att = Self_Attention_Module(2)

    def forward(self, H, mask=None):
        # input (BS M M K N 2)
        BS, M, _, K, N, _ = H.shape
        H = H.reshape(BS,M,M*K,N,2)
        if mask is not None:
            mask = mask.reshape(BS,M,M*K,N,1)
        # H = H.reshape(BS,M,M*K,N,2)
        for i_layer in range(len(self.channel_list) - 1):
            # shape (BS,M,1,K,N,J)
            H = self.decoder_layers[i_layer](H, mask)
        if mask is not None:
            H = H * mask
        H = H.reshape(BS,M,M,K,N,2)
        if self.output == 'diag':
            V = torch.concat([H[:,x:x+1,x:x+1,:,:,:] for x in range(M)],dim=1)
        elif self.output == 'sum':
            V = torch.mean(H,dim=2,keepdim=True)

        # V = self.att(V,V,V,mask)
        return V

class CB_Transformer_v0(nn.Module):
    def __init__(self, channel_list, dk_ratio=None, is_softmax=False,output='diag'):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [CB_layer_v2(in_channel=channel_list[i],
                      out_channel=channel_list[i + 1],
                      is_last_layer=(i == len(channel_list) - 2),
                      media_channel=math.ceil(channel_list[i] * dk_ratio) if dk_ratio else None,
                      is_softmax=is_softmax)
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list
        self.output = output
        # self.att = Self_Attention_Module(2)

    def forward(self, H, mask=None):
        # input (BS M M K N 2)
        BS, M, _, K, N, _ = H.shape
        H = H.clone().reshape(BS,M,M*K,N,2)
        if mask is not None:
            mask = mask.reshape(BS,M,M*K,N,1)
        # H = H.reshape(BS,M,M*K,N,2)
        for i_layer in range(len(self.channel_list) - 1):
            # shape (BS,M,1,K,N,J)
            H = self.decoder_layers[i_layer](H, mask)
        if mask is not None:
            H = H * mask
            mask = mask.reshape(BS,M,M,K,N,1)[:,:,0:1,:]
        H = H.reshape(BS,M,M,K,N,2)
        if self.output == 'diag':
            V = torch.concat([H[:,x:x+1,x,:,:,:] for x in range(M)],dim=1)
        elif self.output == 'sum':
            V = torch.mean(H,dim=2,keepdim=True)

        # V = self.att(V,V,V,mask)
        return V


class ModelGNN(nn.Module):
    def __init__(self,dims):
        super().__init__()
        self.dims = dims

        self.S = nn.ParameterList()
        self.P = nn.ParameterList()
        self.Q = nn.ParameterList()
        self.R = nn.ParameterList()

        for layer in range(len(dims) - 1):
            ini = 1 / torch.sqrt(torch.FloatTensor([dims[layer+1] * dims[layer]]))
            self.S.append(nn.Parameter(torch.rand([2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
                                          requires_grad=True))
            self.P.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
                                          requires_grad=True))
            self.Q.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
                                          requires_grad=True))
            self.R.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
                                          requires_grad=True))
        self.activation = nn.Tanh()

    def complex_matmul_v2(self,A, B):
        return torch.view_as_real(torch.matmul(torch.view_as_complex(A), torch.view_as_complex(B)))

    def forward(self,H,mask=None):
        #BS M M K N
        BS,M,_,K,N,_ = H.shape
        H = H.reshape(BS,1,M,M*K,N,2)
        D = H.clone()
        if mask is not None:
            mask = mask.reshape(BS,M,M*K,N,1)
            mask_un = mask.reshape(BS,1,M,M*K,N,1)
            for i in range(len(self.dims)-1):

                B = self.complex_matmul_v2(self.complex_matmul_v2(D*mask_un,(H*mask_un).transpose(-2,-3)),D*mask_un)
                C = torch.concat([D,B],dim=-1)

                C = C.permute(0,2,3,4,1,5).contiguous().reshape(BS,M,M*K,N,C.shape[1]*C.shape[-1])
                del B
                D_u = torch.matmul(C, self.S[i])
                if mask is not None:
                    C = C * mask
                    D_u += torch.matmul(C.sum(dim=-2,keepdim=True)/(mask.sum(dim=-2,keepdim=True)+1e-12),self.P[i])
                    D_u += torch.matmul(C.sum(dim=-3,keepdim=True)/(mask.sum(dim=-3,keepdim=True)+1e-12),self.Q[i])
                    D_u += torch.matmul(C.sum(dim=[-4,-2], keepdim=True)/(mask.sum(dim=[-4,-2],keepdim=True)+1e-12), self.R[i])
                D = D_u
                if i < len(self.dims)-2:
                    D = self.activation(D)
                D = D.reshape(BS, M, M*K, N, self.S[i].shape[-1] // 2, 2).permute(0, 4, 1, 2, 3, 5).contiguous()
                D = D / torch.sqrt(torch.sum(torch.square(D),dim=[-1,-2,-3,-4],keepdim=True))

                D = D * mask_un
        else:
            for i in range(len(self.dims) - 1):
                B = self.complex_matmul_v2(self.complex_matmul_v2(D, H.transpose(-2, -3)), D)
                C = torch.concat([D, B], dim=-1)

                C = C.permute(0, 2, 3, 4, 1, 5).contiguous().reshape(BS, M, M * K, N, C.shape[1] * C.shape[-1])
                del B
                D_u = torch.matmul(C, self.S[i])
                D_u += torch.matmul(C.mean(dim=-2, keepdim=True), self.P[i])
                D_u += torch.matmul(C.mean(dim=-3, keepdim=True), self.Q[i])
                D_u += torch.matmul(C.mean(dim=[-4, -2], keepdim=True), self.R[i])
                D = D_u
                if i < len(self.dims) - 2:
                    D = self.activation(D)
                D = D.reshape(BS, M, M * K, N, self.S[i].shape[-1] // 2, 2).permute(0, 4, 1, 2, 3, 5).contiguous()
                D = D / torch.sqrt(torch.sum(torch.square(D), dim=[-1, -2, -3, -4], keepdim=True))

        D = D.reshape(BS,M,M,K,N,2)

        V = torch.concat([D[:,x:x+1,x:x+1,:,:,:] for x in range(M)],dim=1)
        return V

# class ModelGNN_v2(nn.Module):
#     def __init__(self,dims):
#         super().__init__()
#         self.dims = dims
#
#         self.S = nn.ParameterList()
#         self.P = nn.ParameterList()
#         self.Q = nn.ParameterList()
#         self.R = nn.ParameterList()
#
#         for layer in range(len(dims) - 1):
#             ini = 1 / torch.sqrt(torch.FloatTensor([dims[layer+1] * dims[layer]]))
#             self.S.append(nn.Parameter(torch.rand([2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
#                                           requires_grad=True))
#             self.P.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
#                                           requires_grad=True))
#             self.Q.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
#                                           requires_grad=True))
#             self.R.append(nn.Parameter(torch.rand([ 2*dims[layer],dims[layer + 1]]) * 2 * ini - ini,
#                                           requires_grad=True))
#         self.activation = nn.Tanh()
#
#     def complex_matmul_v2(self,A, B):
#         return torch.view_as_real(torch.matmul(torch.view_as_complex(A), torch.view_as_complex(B)))
#
#     def forward(self,H):
#         #BS M M K N
#         BS,M,_,K,N,_ = H.shape
#         D_d = torch.concat([H[:,m:m+1,m,:,:,:] for m in range(M)],dim=1) # (bs,M,K,N,2)
#         H = H.reshape(BS,M,M*K,N,2)
#         D = H.clone()
#
#         D_d = D_d.unsqueeze(dim=1) #(BS,J,M,1,K,N,2)
#         H = H.unsqueeze(dim=1)  #   (BS,1,M,M,K,N,2)
#         D = D.unsqueeze(dim=1)  #   (BS,J,M,M,K,N,2)
#
#         for i in range(len(self.dims)-1):
#             Alpha = self.complex_matmul_v2(D_d,H.transpose(-2,-3))
#             B = self.complex_matmul_v2(Alpha,D)
#             C = torch.concat([D_d,B],dim=-1)
#             C = C.permute(0,2,3,4,1,5).contiguous().reshape(BS,M,K,N,C.shape[1]*C.shape[-1])
#
#
#             D1 = torch.matmul(C,self.S[i])
#             D2 = torch.matmul(C.mean(dim=-2,keepdim=True),self.P[i])
#             D3 = torch.matmul(C.mean(dim=-3,keepdim=True),self.Q[i])
#             D4 = torch.matmul(C.mean(dim=-4, keepdim=True), self.R[i])
#             D_d = D1 + D2 + D3 + D4
#             if i < len(self.dims)-2:
#                 D_d = self.activation(D_d)
#             D_d = D_d.reshape(BS, M, K, N, self.S[i].shape[-1] // 2, 2).permute(0, 4, 1, 2, 3, 5).contiguous()
#             D_d = D_d / torch.sqrt(torch.sum(torch.square(D),dim=[-1,-2,-3,-4],keepdim=True))
#
#             D = D.reshape(BS,-1,M,M,K,N,2)
#             for m in range(M):
#                 D[:,:,m,m,:,:,:] = D_d[:,:,m,:,:,:]
#             D = D.reshape(BS,-1,M,M*K,N,2)
#
#         return D



if __name__ == '__main__':
    M = 3
    K = 4
    N = 16
    BS = 1
    dummy_input = torch.randn(BS, M, M, K, N, 2)
    mask = torch.ones(BS,M,M,K,N)
    # model = CB_Transformer([2, 32, 32, 32, 2])
    model = CB_Transformer_v2([2,32,32,32,2])
    out = model(dummy_input,mask)
    print(out.shape)
