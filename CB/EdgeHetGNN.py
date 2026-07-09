import torch
from torch import nn
class EdgeGCN(nn.Module):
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
        self.SG = nn.ModuleList()

        dim = [input_dim] + hidden_dim + [output_dim]
        for i in range(len(dim) - 1):
            og, pg, qg, rg, sg = nn.Linear(dim[i], dim[i + 1], bias=True), nn.Linear(dim[i], dim[i + 1], bias=False), \
                             nn.Linear(dim[i], dim[i + 1], bias=False), nn.Linear(dim[i], dim[i + 1], bias=False), \
                nn.Linear(dim[i], dim[i + 1], bias=False)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
            self.OG.append(og)
            self.PG.append(pg)
            self.QG.append(qg)
            self.RG.append(rg)
            self.SG.append(sg)
        self.activation = nn.LeakyReLU()

        self.batch_norms = nn.ModuleList()
        for layer in range(len(hidden_dim)):
            self.batch_norms.append(nn.BatchNorm1d(1))

    def forward(self, h,mask=None):
        # h = h.transpose(1,2)
        if mask is not None:
            mask = mask.unsqueeze(-1)
        for layer in range(len(self.hidden_dim) + 1):
            h = self.joint_equivariance(h, layer,mask)
            if layer < len(self.hidden_dim):
                h = self.batch_norms[layer](h.reshape(-1, 1)).reshape(h.shape)
                h = self.activation(h)
            else:
                pass
            if mask is not None:
                h = h * mask
        v = torch.concat([h[:, x:x + 1, x:x + 1, :, :, :] for x in range(self.M)], dim=1)
        return v

    def joint_equivariance(self, mats, layer,mask):

        updated_mats_1 = self.OG[layer](mats)


        if mask is None:
            updated_mats_1 += self.PG[layer](torch.sum(mats, dim=[1,4], keepdim=True)) / (self.M * self.N)
            updated_mats_1 += self.QG[layer](torch.sum(mats, dim=[2,3], keepdim=True)) / (self.M * self.K)
            updated_mats_1 += self.RG[layer](torch.sum(mats, dim=3, keepdim=True)) / (self.K)
            updated_mats_1 += self.SG[layer](torch.sum(mats, dim=4, keepdim=True)) / (self.N)

        else:
            updated_mats_1 += self.PG[layer](torch.sum(mats, dim=[1,4], keepdim=True)) / (mask.sum(dim=[1,4],keepdim=True)+1e-12)
            updated_mats_1 += self.QG[layer](torch.sum(mats, dim=[2,3], keepdim=True)) / (mask.sum(dim=[2,3],keepdim=True)+1e-12)
            updated_mats_1 += self.RG[layer](torch.sum(mats, dim=3, keepdim=True)) / (mask.sum(dim=3,keepdim=True)+1e-12)
            updated_mats_1 += self.SG[layer](torch.sum(mats, dim=4, keepdim=True)) / (mask.sum(dim=4,keepdim=True)+1e-12)

        return updated_mats_1