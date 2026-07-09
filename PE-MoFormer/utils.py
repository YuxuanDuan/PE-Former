import torch
import numpy as np
import torch.nn as nn

def channel2data(*args):
    """
    sigma2_set has not been used by now.
    for a graph, the id of nodes are ordered as follows:
    0   1   2   3
    4   5   6   7
    """
    res = []
    for arg in args:
        real_arg = torch.stack([torch.FloatTensor(np.real(sample)) for sample in arg],
                             dim=0)  # 和torch.Tensor的作用一样，都是生成float-tensor
        imag_arg = torch.stack([torch.FloatTensor(np.imag(sample)) for sample in arg], dim=0)
        res.append(torch.stack([real_arg, imag_arg], dim=-1))

    return res

def send2device(device,*args):
    res = []
    for arg in args:
        if arg is not None:
            res.append(arg.to(device))
        else:
            res.append(None)
    return res


def get_batch_iter(train_size, batch_size):
    num_batch, num_rest = train_size // batch_size, train_size % batch_size
    # if batch_size == 1:
    #     raise ValueError('batch size must be greater than 1.')
    shuffled_id = np.random.permutation(train_size)
    batch_id_list = list()
    for i in range(num_batch):
        batch_id_list.append(shuffled_id[batch_size * i: batch_size * (i + 1)])
    batch_id_list.append(shuffled_id[num_batch * batch_size:]) if num_rest >0 else None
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


def normalize_total_constraint(batch_pred, Pt):

    V = torch.view_as_complex(batch_pred.contiguous())
    num_dim = V.dim()
    p = torch.sum(torch.sum(torch.square(batch_pred), dim=-1), dim=[x for x in range(1,num_dim)], keepdim=True)
    V = V * torch.sqrt(Pt / (p+1e-12))
    return torch.view_as_real(V)

def normalize_power_allocation(batch_pred, Pt):
    batch_pred= torch.abs(batch_pred).sum(-1).squeeze(-1)
    p_sum = torch.sum(torch.square(batch_pred),dim=1,keepdim=True)
    batch_pred = batch_pred * torch.sqrt(Pt / (p_sum +1e-12))
    return batch_pred

def normalize_perBS_constraint(batch_pred, Pt):

    V = torch.view_as_complex(batch_pred.contiguous())
    num_dim = V.dim()
    p = torch.sum(torch.sum(torch.square(batch_pred), dim=-1), dim=[x for x in range(2,num_dim)], keepdim=True)
    V = V * torch.sqrt(Pt / (p+1e-12))
    return torch.view_as_real(V)

def normalize_MCPA(batch_pred,Pt):
    _,M,_,K,*_ = batch_pred.shape
    batch_pred = torch.abs(batch_pred)
    batch_pred = torch.diagonal(batch_pred.sum(-1), dim1=-1, dim2=-2).reshape(-1, M, K)
    cell_power_sum =  torch.clamp(torch.sum(batch_pred, dim=-1, keepdim=True),max=1.0)

    # cell_power_sum = nn.Softmax(dim=-2)(torch.sum(batch_pred, dim=-1, keepdim=True))
    # cell_power_sum = cell_power_sum / torch.max(cell_power_sum,dim=-2,keepdim=True)[0]
    batch_pred = batch_pred / batch_pred.sum(-1,keepdim=True)  * cell_power_sum * Pt
    # power_sum = batch_pred.sum(-1,keepdim=True)
    # batch_pred = batch_pred * (Pt / power_sum)
    return batch_pred

def SE_MAX_MISO(batch_input: np.array, batch_pred: np.array, sigma2):
    H = torch.view_as_complex(batch_input)
    V = torch.view_as_complex(batch_pred)
    received_signals = torch.square(torch.abs(torch.bmm(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=2) - Ps
    data_rates = torch.sum(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1)
    loss = torch.neg(torch.mean(data_rates))
    return loss

def SE_MAX_MIMO(batch_input: np.array, batch_pred: np.array, sigma2):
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
        Interfer_with_noise = SigmaHVVM + sigma2*torch.eye(S,device=batch_pred.device)
        SINR = torch.bmm(HVVM,torch.inverse(Interfer_with_noise))
        data_rates += torch.log2(torch.linalg.det(torch.eye(S,device=batch_pred.device) + SINR))
    loss = torch.neg(torch.real(torch.mean(data_rates)))

    return loss

def SE_MAX_CB(batch_input,batch_pred,sigma):
    _,M,_,K,N,_ = batch_input.shape
    H = torch.view_as_complex(batch_input)
    V = torch.view_as_complex(batch_pred)
    data = 0.
    for m in range(M):
        rec_m_samecell = torch.square(torch.abs(H[:,m,m,:,:].matmul(V[:,m,0,:,:].transpose(-1,-2))))
        sig_p = torch.diagonal(rec_m_samecell,dim1=-1,dim2=-2) # BS,K
        # intra_p = torch.sum(rec_m_s,dim=-1)-sig_p

        ref_m_all = torch.square(torch.abs(H[:,m,:,:,:].matmul(V[:,:,0,:,:].transpose(-1,-2)))) # BS,M,K,K
        inf = ref_m_all.sum(1).sum(-1)- sig_p

        data += torch.sum(torch.real(torch.log2(1 + sig_p/(sigma + inf + 1e-9))),dim=-1)
    return torch.neg(data.mean())

def SE_MAX_WBMISO(batch_input,batch_pred,sigma2):
    H = torch.view_as_complex(batch_input)
    V = torch.view_as_complex(batch_pred)
    received_signals = torch.square(torch.abs(torch.matmul(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=-1) - Ps
    data_rates = torch.sum(torch.log2(1 + Ps / (sigma2 + Pi)), dim=[-1,-2])
    loss = torch.neg(torch.mean(data_rates))
    return loss

def SE_MAX_PC(batch_input, batch_pred, sigma2):
    p_diag = torch.diag_embed(batch_pred)
    h = torch.square(batch_input[...,0].matmul(p_diag))

    Ps = torch.diagonal(h, dim1=-2, dim2=-1)
    Pi = torch.sum(h, dim=-1) - Ps
    data_rates = torch.sum(torch.log2(1 + Ps / (sigma2 + Pi)),dim=-1)
    loss = torch.neg(torch.mean(data_rates))
    return loss

def SE_MAX_MCPA(batch_input,batch_pred,sigma2=1e-5):
    '''

    :param batch_input:  shape (BS,M,M,K,K,2)
    :param batch_pred:   shape (BS,M,K)
    :param sigma2:
    :return:
    '''
    _,M,_,K,_,_ = batch_input.shape
    batch_input = batch_input.sum(-1)
    batch_input = batch_input.transpose(2,3).reshape(-1,M*K,M*K)
    batch_power = torch.square(batch_input)

    batch_pred = torch.diag_embed(batch_pred.reshape(-1,M*K))
    batch_receive = batch_power.matmul(batch_pred)
    sig_power = torch.diagonal(batch_receive,dim1=-1,dim2=-2)
    int_power = torch.sum(batch_receive,dim=-1) - sig_power
    rate = torch.log2(1 + sig_power/(int_power+sigma2)).sum(-1)
    loss = -1 * torch.mean(rate)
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

# def max_min_rate(batch_input: np.array, batch_pred: np.array, batch_labels, sigma2):
#     H = torch.view_as_complex(batch_input)  # shape(256,4,2)(batch,K,N)
#     V_star = torch.view_as_complex(batch_labels)
#     V = torch.view_as_complex(batch_pred)  # shape(256,2,4)
#
#     # mse_loss = torch.mean(torch.square(torch.norm(V - V_star, dim=(1, 2))))
#
#     received_signals = torch.square(torch.abs(torch.bmm(H, V)))
#     Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
#     Pi = torch.sum(received_signals, dim=2) - Ps
#     data_min = torch.min(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1)
#     loss = torch.neg(torch.mean(data_min.values))
#
#     return loss

def MAX_MIN_MISO(batch_input: np.array, batch_pred: np.array, sigma2):
    H = torch.view_as_complex(batch_input)
    V = torch.view_as_complex(batch_pred)
    received_signals = torch.square(torch.abs(torch.bmm(H, V)))
    Ps = torch.diagonal(received_signals, dim1=-2, dim2=-1)
    Pi = torch.sum(received_signals, dim=2) - Ps
    data_rates = torch.min(torch.log2(1 + Ps / (sigma2 + Pi)), dim=1).values
    loss = torch.neg(torch.mean(data_rates))
    return loss


def supervised_criterion(preds, labels):
    loss = torch.mean(torch.pow(torch.sub(preds, labels), 2))
    return loss

def MISO_MODEL_BASED(V:torch.Tensor,H:torch.Tensor,mask=None):
    sigma = 1
    BS,N,K,_ = V.shape
    # 把天线维相加
    if mask is not None:
        V = V * mask.transpose(-3,-2)
    V = V.sum(dim=1,keepdim=False)
    P,Lambda = V[...,0],V[...,1]
    # 处理一下可能的小于0的数,这里用的是绝对值
    P,Lambda = torch.abs(P),torch.abs(Lambda)
    # P = (Pt/P.sum(dim=-1,keepdim=True)) * P
    # Lambda = (Pt/Lambda.sum(dim=-1,keepdim=True)) *Lambda
    # print(torch.mean(P.sum(-1)))
    P,Lambda = P.to(torch.complex64),Lambda.to(torch.complex64)
    H = torch.view_as_complex(H)
    Lambda_matrix = torch.diag_embed(Lambda)
    Identity = torch.eye(N,dtype=H.dtype,device=H.device).unsqueeze(dim=0)
    H_H = torch.conj(H).transpose(-1,-2)

    H_HL = torch.matmul(H_H,Lambda_matrix)

    denominator = torch.linalg.inv(Identity + 1/(sigma^2) * torch.matmul(H_HL,H))
    P_matrix = torch.sqrt(P/(torch.norm(torch.matmul(denominator,H_H),dim=1)+1e-9))
    P_matrix = torch.diag_embed(P_matrix)
    if mask is not None:
        V = torch.matmul(denominator,
                         torch.matmul(H_H, P_matrix) * mask.squeeze(-1).transpose(-2,-1))\
            * mask.squeeze(-1).transpose(-2,-1)

    else:
        V = torch.matmul(denominator,
                     torch.matmul(H_H,P_matrix))
    # H_H_H = H.matmul(H_H)
    # LHHH = Lambda_matrix.matmul(H_H_H)
    # Identity = torch.eye(K,dtype=H.dtype,device=H.device).unsqueeze(dim=0)
    # denominator = torch.linalg.inv(sigma**2 * Identity + LHHH)
    # V = torch.matmul(H_H,denominator).matmul(P_matrix)
    if mask is not None:
        return torch.view_as_real(V) * mask.transpose(-2, -3)
    else:
        return torch.view_as_real(V)