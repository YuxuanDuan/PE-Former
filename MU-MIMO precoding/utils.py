import torch
import numpy as np
import torch.nn as nn


def mix_real_and_imag(input_matrix):
    input_dim = input_matrix.shape[1] // 2
    real_of_input_dim = input_matrix[:, :input_dim]
    imag_of_input_dim = input_matrix[:, input_dim:]
    mixed_output = torch.empty(input_matrix.shape)
    mixed_output[:, 0::2] = real_of_input_dim
    mixed_output[:, 1::2] = imag_of_input_dim
    return mixed_output


def channel2data(*args):
    """
    sigma2_set has not been used by now.
    for a graph, the id of nodes are ordered as follows:
    0   1   2   3
    4   5   6   7
    """
    H_set, V_set = args

    real_h = torch.stack([torch.FloatTensor(np.real(H)) for H in H_set], dim=0) # 和torch.Tensor的作用一样，都是生成float-tensor
    imag_h = torch.stack([torch.FloatTensor(np.imag(H)) for H in H_set], dim=0)
    data = torch.stack([real_h, imag_h], dim=-1)

    real_h = torch.stack([torch.FloatTensor(np.real(V)) for V in V_set], dim=0)
    imag_h = torch.stack([torch.FloatTensor(np.imag(V)) for V in V_set], dim=0)
    label = torch.stack([real_h, imag_h], dim=-1)

    return data, label


def get_batch_iter(train_size, batch_size):
    num_batch, num_rest = train_size // batch_size, train_size % batch_size
    if batch_size == 1:
        raise ValueError('batch size must be greater than 1.')
    shuffled_id = np.random.permutation(train_size)
    batch_id_list = list()
    for i in range(num_batch):
        batch_id_list.append(shuffled_id[batch_size * i: batch_size * (i + 1)])
    if num_rest > 0:
        batch_id_list.append(shuffled_id[num_batch * batch_size:])
    batch_id_iter = iter(batch_id_list)
    return batch_id_iter, num_batch + 1 if num_rest else 0


def get_batch(train_set, selected_id):
    if isinstance(train_set, torch.Tensor):
        # batch_input = torch.stack([train_set[idx, :] for idx in selected_id], dim=0)
        batch_input = train_set[selected_id, :]
    elif isinstance(train_set, list):
        batch_input = [train_set[idx] for idx in selected_id]
    else:
        raise ValueError('unsupported type of train set.')
    return batch_input


def normalize_precoder(batch_pred, Pt, allocation):
    V = torch.view_as_complex(batch_pred.contiguous())
    num_dim = V.dim()
    p = torch.sum(torch.sum(torch.square(batch_pred), dim=-1), dim=[x for x in range(1,num_dim)], keepdim=True)
    V = V * torch.sqrt(Pt / (p+1e-12))
    return torch.view_as_real(V)



def unsupervised_criterion(batch_input: np.array, batch_pred: np.array, batch_labels, sigma2):

    H = torch.view_as_complex(batch_input) # shape(256,4,2)(batch,K,N)
    V_star = torch.view_as_complex(batch_labels)
    V = torch.view_as_complex(batch_pred) # shape(256,2,4)

    # mse_loss = torch.mean(torch.square(torch.norm(V - V_star, dim=(1, 2))))

    received_signals = torch.square(torch.abs(torch.bmm(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=2) - Ps
    data_rates = torch.sum(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1)
    loss = torch.neg(torch.mean(data_rates))

    return loss

def unsupervised_criterion_mimo(batch_input: np.array, batch_pred: np.array, sigma2,device):
    data_rates = 0.
    K = batch_input.shape[1]
    S = batch_input.shape[2]
    H = torch.view_as_complex(batch_input) # shape(256,4,2)(batch,K,N)
    V = torch.view_as_complex(batch_pred) # shape(256,2,4)
    ViVi_list = []
    for i in range(K):
        Vi = V[:,:,i,:]
        ViVi_list.append(torch.bmm(Vi,torch.conj(torch.transpose(Vi,1,2))))
    Sum_Vi = 0.
    for i in range(K):
        Sum_Vi += ViVi_list[i]
    ExcludeVi_list = [Sum_Vi - x for x in ViVi_list]


    for i in range(K):
        Vm = V[:,:,i,:]
        Hm = H[:,i,:,:]
        HV = torch.bmm(Hm,Vm)
        HVVM = torch.bmm(HV,torch.transpose(torch.conj(HV),1,2))
        ExcludeVi = ExcludeVi_list[i]
        SigmaHVVM = torch.bmm(torch.bmm(Hm,ExcludeVi),torch.conj(torch.transpose(Hm,1,2)))
        Interfer_with_noise = SigmaHVVM + sigma2*torch.eye(S,device=device)
        SINR = torch.bmm(HVVM,torch.inverse(Interfer_with_noise))
        data_rates += torch.log2(torch.linalg.det(torch.eye(S,device=device) + SINR))
    loss = torch.neg(torch.real(torch.mean(data_rates)))

    return loss

def max_min_rate_mimo(batch_input: np.array, batch_pred: np.array, sigma2,device):
    data_rates = 0.
    K = batch_input.shape[1]
    M = batch_input.shape[2]
    H = torch.view_as_complex(batch_input) # shape(256,4,2)(batch,K,N)
    V = torch.view_as_complex(batch_pred) # shape(256,2,4)
    ViVi_list = []
    for i in range(K):
        Vi = V[:,:,i,:]
        ViVi_list.append(torch.bmm(Vi,torch.conj(torch.transpose(Vi,1,2))))
    Sum_Vi = 0.
    for i in range(K):
        Sum_Vi += ViVi_list[i]
    ExcludeVi_list = [Sum_Vi - x for x in ViVi_list]

    data_rates = torch.zeros(K,device = device)
    for i in range(K):
        Vm = V[:,:,i,:]
        Hm = H[:,i,:,:]
        HV = torch.bmm(Hm,Vm)
        HVVM = torch.bmm(HV,torch.transpose(torch.conj(HV),1,2))
        ExcludeVi = ExcludeVi_list[i]
        SigmaHVVM = torch.bmm(torch.bmm(Hm,ExcludeVi),torch.conj(torch.transpose(Hm,1,2)))
        Interfer_with_noise = SigmaHVVM + sigma2*torch.eye(M,device=device)
        SINR = torch.bmm(HVVM,torch.inverse(Interfer_with_noise))
        data_rates[i] = ( torch.log2(torch.linalg.det(torch.eye(M,device=device) + SINR))).mean()
    data_min = torch.min(data_rates)
    loss = torch.neg(data_min)
    return loss

def max_min_rate(batch_input: np.array, batch_pred: np.array, batch_labels, sigma2):
    H = torch.view_as_complex(batch_input)  # shape(256,4,2)(batch,K,N)
    V_star = torch.view_as_complex(batch_labels)
    V = torch.view_as_complex(batch_pred)  # shape(256,2,4)

    # mse_loss = torch.mean(torch.square(torch.norm(V - V_star, dim=(1, 2))))

    received_signals = torch.square(torch.abs(torch.bmm(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=2) - Ps
    data_min = torch.min(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1)
    loss = torch.neg(torch.mean(data_min.values))

    return loss

def performance(batch_input: np.array, batch_pred: np.array, batch_labels, sigma2):
    H = torch.view_as_complex(batch_input)
    V_star = torch.view_as_complex(batch_labels)
    V = torch.view_as_complex(batch_pred)

    # mse_loss = torch.mean(torch.square(torch.norm(V - V_star, dim=(1, 2))))

    received_signals = torch.square(torch.abs(torch.bmm(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=2) - Ps
    data_rates = torch.sum(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1)

    loss = data_rates.cpu().detach().numpy()
    cond = torch.linalg.cond(torch.view_as_complex(batch_input)).cpu().detach().numpy()

    return cond, loss


def supervised_criterion(preds, labels):
    criterion = nn.MSELoss()

    loss = torch.mean(torch.pow(torch.sub(preds, labels), 2))
    loss_ = criterion(preds, labels)

    return loss
