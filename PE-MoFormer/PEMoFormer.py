import math

import torch
from torch import nn

from module_recipe import AttentionSelector, FFNSelector, uses_diagonal_module, uses_nested_attention


class SelfAttentionModule(nn.Module):
    def __init__(self, in_channel, media_channel, is_softmax=False):
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([0.5 / in_channel / media_channel]))
        self.Wq = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wk = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wv = nn.Parameter(torch.randn([in_channel, media_channel], requires_grad=True) * 2 * ini - ini)
        self.Wo = nn.Parameter(torch.randn([media_channel, in_channel], requires_grad=True) * 2 * ini - ini)
        self.media_channel = media_channel
        self.is_softmax = is_softmax

    def cal_attention(self, q, k, v, n_feature=1, is_softmax=False):
        att_score = torch.matmul(q, k) / math.sqrt(n_feature)
        if is_softmax:
            att_score = nn.Softmax(dim=-1)(att_score)
        return torch.matmul(att_score, v)

    def forward(self, H, mask):
        dim = H.dim()
        q = H.matmul(self.Wq)
        k = H.matmul(self.Wk)
        v = H.matmul(self.Wv)

        if mask is not None:
            q = q * mask
            k = k * mask
            v = v * mask

        order = list(range(dim))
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


class PermutationStructuredFFN(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer):
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([6 / (in_channel + out_channel)]))
        self.param_list = nn.ParameterList()
        for _ in range(6):
            self.param_list.append(
                nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
            )
        self.is_last_layer = is_last_layer
        self.activation = nn.Tanh()

    def forward(self, Sig, mask):
        Sig_up = torch.matmul(Sig, self.param_list[0])
        if mask is None:
            for i in range(1, Sig.dim() - 1):
                Sig_up += torch.mean(Sig, dim=-(i + 1), keepdim=True).matmul(self.param_list[i])
        else:
            for i in range(1, Sig.dim() - 1):
                Sig_up += (
                    torch.sum(Sig, dim=-(i + 1), keepdim=True)
                    / (mask.sum(dim=-(i + 1), keepdim=True) + 1e-9)
                ).matmul(self.param_list[i])
        Sig = Sig_up
        if not self.is_last_layer:
            Sig = self.activation(Sig)
        Sig_sum = torch.sum(torch.square(Sig), dim=[x for x in range(1, Sig.dim() - 1)], keepdim=True)
        return Sig / torch.sqrt(Sig_sum + 1e-12)


class DenseFFN(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer):
        super().__init__()
        ini = torch.sqrt(torch.FloatTensor([6 / (in_channel + out_channel)]))
        self.weight = nn.Parameter(torch.rand([in_channel, out_channel], requires_grad=True) * 2 * ini - ini)
        self.bias = nn.Parameter(torch.zeros([out_channel], requires_grad=True))
        self.is_last_layer = is_last_layer
        self.activation = nn.Tanh()

    def forward(self, Sig, mask):
        out = torch.matmul(Sig, self.weight) + self.bias
        if mask is not None:
            out = out * mask
        if not self.is_last_layer:
            out = self.activation(out)
        Sig_sum = torch.sum(torch.square(out), dim=[x for x in range(1, out.dim() - 1)], keepdim=True)
        out = out / torch.sqrt(Sig_sum + 1e-12)
        if mask is not None:
            out = out * mask
        return out


class NestedAttentionModule(nn.Module):
    def __init__(self, in_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.att_local = SelfAttentionModule(in_channel, media_channel, is_softmax)
        self.att_global = SelfAttentionModule(in_channel, media_channel, is_softmax)
        self.local_ffn_ps = PermutationStructuredFFN(2 * in_channel, in_channel, is_last_layer)
        self.local_ffn = DenseFFN(2 * in_channel, in_channel, is_last_layer)

    def forward(self, H, mask, num_subset, num_ltoken, ffn_selector):
        *x_dims, _, num_feature, num_channel = H.shape
        H_1 = self.att_local(H, mask)
        H_re = H.reshape(*x_dims, num_subset, num_ltoken, num_feature, num_channel)

        if mask is not None:
            mask_re = mask.reshape(*x_dims, num_subset, num_ltoken, num_feature, 1)
        else:
            mask_re = None

        H_2 = self.att_global(H_re, mask_re).reshape(H.shape)
        local_ffn = self.local_ffn_ps if ffn_selector == FFNSelector.FFN_PS else self.local_ffn
        H = local_ffn(torch.concat([H_1, H_2], dim=-1), mask)
        if mask is not None:
            H = H * mask
        return H


class SelectorDrivenEncoderLayer(nn.Module):
    def __init__(self, in_channel, out_channel, is_last_layer, media_channel, is_softmax=False):
        super().__init__()
        self.att_branches = nn.ModuleDict(
            {
                AttentionSelector.ATT.value: SelfAttentionModule(in_channel, media_channel, is_softmax),
                AttentionSelector.ATT_PS.value: SelfAttentionModule(in_channel, media_channel, is_softmax),
            }
        )
        self.natt_branches = nn.ModuleDict(
            {
                AttentionSelector.NATT.value: NestedAttentionModule(in_channel, is_last_layer, media_channel, is_softmax),
                AttentionSelector.NATT_PS.value: NestedAttentionModule(
                    in_channel, is_last_layer, media_channel, is_softmax
                ),
            }
        )
        self.ffn_branches = nn.ModuleDict(
            {
                FFNSelector.FFN.value: DenseFFN(2 * in_channel, out_channel, is_last_layer),
                FFNSelector.FFN_PS.value: PermutationStructuredFFN(2 * in_channel, out_channel, is_last_layer),
            }
        )

    def forward(self, H, module_recipe, mask, num_subset, num_ltoken):
        if uses_nested_attention(module_recipe):
            H_1 = self.natt_branches[module_recipe.attention_selector.value](
                H, mask, num_subset, num_ltoken, module_recipe.ffn_selector
            )
        else:
            H_1 = self.att_branches[module_recipe.attention_selector.value](H, mask)

        H = self.ffn_branches[module_recipe.ffn_selector.value](torch.concat([H, H_1], dim=-1), mask)
        if mask is not None:
            H = H * mask
        return H


class PEMoFormer(nn.Module):
    def __init__(self, channel_list, dk_ratio=1.0, is_softmax=False):
        super().__init__()
        self.encoder_layers = nn.ModuleList(
            [
                SelectorDrivenEncoderLayer(
                    in_channel=channel_list[i],
                    out_channel=channel_list[i + 1],
                    is_last_layer=(i == len(channel_list) - 2),
                    media_channel=math.ceil(channel_list[i] * dk_ratio),
                    is_softmax=is_softmax,
                )
                for i in range(len(channel_list) - 1)
            ]
        )
        self.channel_list = channel_list

    def forward(self, H, module_recipe, mask=None, joint_dim1=1):
        if mask is not None:
            mask = mask.unsqueeze(-1)

        *X, num_subset, num_ltoken, num_feature, num_channel = H.shape
        if uses_nested_attention(module_recipe):
            H = H.reshape(*X, num_subset * num_ltoken, num_feature, num_channel)
        else:
            num_subset, num_ltoken = None, None

        for layer in self.encoder_layers:
            H = layer(H, module_recipe, mask=mask, num_subset=num_subset, num_ltoken=num_ltoken)

        if uses_nested_attention(module_recipe):
            H = H.reshape(*X, num_subset, num_ltoken, num_feature, num_channel)
        if uses_diagonal_module(module_recipe):
            H = torch.concat([H[:, x : x + 1, x : x + 1, ...] for x in range(H.shape[joint_dim1])], dim=1)

        return H
