import torch
from torch import nn
import math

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
        self.batch_norms = nn.BatchNorm1d(1)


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
            # Sig = self.batch_norms(Sig.reshape(-1,1)).reshape(Sig.shape)
            Sig = self.activation(Sig)
        # normalize
        Sig_sum = torch.sum(torch.square(Sig),dim=[x for x in range(1,Sig.dim()-1)],keepdim=True) ########################################
        Sig = Sig / torch.sqrt(Sig_sum)
        return Sig




class GCN_layer(nn.Module):
    def __init__(self, in_channel,out_channel, is_last_layer):
        super().__init__()
        self.ffn = FFN(in_channel,out_channel,is_last_layer)

    def forward(self, H,nested, mask):
        H = self.ffn(H,mask)
        if mask is not None:
            H = H * mask
        return H






class EdgeGCN(nn.Module):
    def __init__(self, channel_list):
        super().__init__()
        self.gcn_layers = nn.ModuleList(
            [GCN_layer(in_channel=channel_list[i],
                           out_channel=channel_list[i + 1],
                           is_last_layer=(i == len(channel_list) - 2)
                       )
             for i in range(len(channel_list) - 1)]
        )
        self.channel_list = channel_list


    def forward(self, H, nested=True,joint=True,mask=None):
        if mask is not None:
            mask = mask.unsqueeze(-1)
        for i_layer in range(len(self.channel_list)-1):
            H = self.gcn_layers[i_layer](H,nested,mask=mask)

        if joint:
            H = torch.concat([H[:,x:x+1,x:x+1,:,:,:] for x in range(H.shape[1])],dim=1)
        return H



if __name__ == '__main__':
    N = 16
    K = 4
    M = 3
    S = 2
    BS = 1
    mask = None
    model = EdgeGCN([2,32,32,32,2])
    MIMO_input = torch.randn(BS,K,S,N,2)

    out = model(MIMO_input,nested=True,joint=False,mask=mask)
    print(out.shape)
    #
    #
    # MISO_input = torch.randn(BS,K,N,2)
    # out = model(MISO_input,nested=False, joint=False,mask = mask)
    # print(out.shape)

    CB_input = torch.randn(BS,M,M,K,S,N,2)
    out = model(CB_input,nested=True, joint=True,mask = mask)
    print(out.shape)