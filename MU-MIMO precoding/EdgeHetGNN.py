import torch
from torch import nn
class SumEdgeHetGNN(nn.Module):
    def __init__(self, N, K, M, input_dim, hidden_dim, output_dim, device):
        super().__init__()
        self.N = N
        self.K = K
        self.M = M
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = device

        self.OG = nn.ModuleList()
        self.PG = nn.ModuleList()
        self.QG = nn.ModuleList()
        self.RG = nn.ModuleList()


        dim = [input_dim] + hidden_dim + [output_dim]
        for i in range(len(dim) - 1):
            og, pg, qg, rg = nn.Linear(dim[i], dim[i + 1], bias=True), nn.Linear(dim[i], dim[i + 1], bias=False), \
                             nn.Linear(dim[i], dim[i + 1], bias=False), nn.Linear(dim[i], dim[i + 1], bias=False)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
            self.OG.append(og)
            self.PG.append(pg)
            self.QG.append(qg)
            self.RG.append(rg)
        self.activation = nn.LeakyReLU()

        self.batch_norms = nn.ModuleList()

        for layer in range(len(hidden_dim)):
            self.batch_norms.append(nn.BatchNorm1d(1))

    def forward(self, h,mask=None):
        if mask is not None:
            mask = mask.unsqueeze(-1)
        for layer in range(len(self.hidden_dim) + 1):
            h = self.joint_equivariance(h, layer,mask)
            if layer < len(self.hidden_dim):
                h = self.batch_norms[layer](h.reshape(-1, 1)).reshape(h.shape)
                h = self.activation(h)
            else:
                pass
        v = h.reshape(-1, self.K, self.M, self.N, self.output_dim)
        if mask is not None:
            v = v * mask
        v = v.permute(0,3,1,2,4)
        return v

    def joint_equivariance(self, mats, layer,mask):

        updated_mats_1 = self.OG[layer](mats)
        updated_mats_2 = self.PG[layer](torch.sum(mats, dim=1,keepdim=True))
        updated_mats_3 = self.QG[layer](torch.sum(mats, dim=2, keepdim=True))
        updated_mats_4 = self.RG[layer](torch.sum(mats, dim=3, keepdim=True))

        if mask is None:
            updated_mats = updated_mats_1 + updated_mats_2 / (self.K) + updated_mats_3 / (
            self.N) + updated_mats_4 / (self.M)
        else:
            sum_K,sum_S,sum_M = mask.sum(dim=1,keepdim=True)[:,:,:1,:1], mask.sum(dim=2,keepdim=True)[:,:1,:,:1],mask.sum(dim=3,keepdim=True)[:,:1,:1,:]
            updated_mats = updated_mats_1 + updated_mats_2 / sum_K + updated_mats_3 / sum_S + updated_mats_4 / sum_M
            updated_mats = updated_mats * mask
        del updated_mats_1, updated_mats_2, updated_mats_3, updated_mats_4

        return updated_mats