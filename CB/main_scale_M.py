import torch
import torch.optim as optim
import scipy.io as sio
import json
from EdgeHetGNN import EdgeGCN
from Transformer import PE_Former_CB,ModelGNN
from HierFormer import HierFormer
from Transformer_2D_CB import Transformer_2D_CB
from datetime import datetime
from utils import *
from data_process import *
import os
import argparse
import math


parser = argparse.ArgumentParser()
parser.add_argument('-n','--name', type=str, default=None)
args = parser.parse_args()

# parameters of environment
M = 3
M_min = 2
M_max = 6
M_min_seen = 3
M_max_seen = 5

unseen_list = [x for x in range(M_min,M_max+1) if x < M_min_seen or x > M_max_seen]

K = 8
N = 64
L = 15 # nums of paths
beta = [1] * K
SNR = 10  # SNR in dB
allocation = 'non-uniform'
unit_quantity = 'noise'

if unit_quantity == 'power':   # 如果单位化的是功率，即Pt = 1
    Pt = 1
    sigma2 = 1 / (10 ** (SNR / 10))
elif unit_quantity == 'noise':
    sigma2 = 1
    Pt = (10 ** (SNR / 10))


train_size = 4000
test_size = 400
batch_size =50
num_epoch = 100
model_name = 'HierFormer'
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

###################################### load data ########################################

data_path = f'data/Train_SV_CB4000_M_scale_F{M_min_seen}T{M_max_seen}_K{K}Nt{N}.mat'
test_path = f'data/Test_SV_CB400_M_scale_F{M_min}T{M_max}_K{K}Nt{N}_Label.mat'

dr_train_list = []
dr_test_list = []
data_set = sio.loadmat(data_path)
H_train_set = data_set['H_mat'][:train_size]
train_mask = data_set['mask'][:train_size]
train_set,*_ = channel2data(H_train_set)
train_mask = torch.tensor(train_mask,dtype=torch.float)


data = sio.loadmat(test_path)
H_test_set, V_test_set, R_test_set, test_mask = data['H_mat'], data['V_mat'], data['rate_mat'], data['mask']
test_set, test_label_set = channel2data(H_test_set, V_test_set)
test_mask = torch.tensor(test_mask,dtype=torch.float)


test_label_set = test_label_set.unsqueeze(dim=2)
test_label_set = normalize_precoder_CB(test_label_set,Pt,allocation)
loss = CB_loss(test_set,test_label_set,sigma2,'cpu')
print(train_set.shape,test_set.shape,test_label_set.shape)
print(f'wmmse rate {-1*loss}')


#
#
train_set = train_set.to(device)
train_mask = train_mask.to(device)
test_set = test_set.to(device)
test_mask = test_mask.to(device)

# ################################## load model ############################################
if model_name in {'EdgeGCN'}:
    input_dim = 2
    hidden_dim =[64,64,64,64]
    output_dim = 2
    model = EdgeGCN([input_dim]+hidden_dim+[output_dim])

elif model_name == 'PE-Former':
    input_dim = 2
    hidden_dim = [32,32,32]
    output_dim = 2
    model = PE_Former_CB([input_dim]+hidden_dim+[output_dim],1)
elif model_name == 'PE-Former w/o diag Module':
    input_dim = 2
    hidden_dim = [32,32,32]
    output_dim = 2
    model = PE_Former_CB([input_dim]+hidden_dim+[output_dim],1,output='sum')
elif model_name == 'HPE-Former':
    input_dim = 2
    hidden_dim = [16,16,16]
    output_dim = 2
    model = HierFormer([input_dim]+hidden_dim+[output_dim],N)

model.to(device)

learning_rate = 2e-3
if model_name == 'HierFormer':
    learning_rate = 5e-4
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9) #### 100->50

load_model = False
load_learning_rate_from_saved_model = False
model_path = 'saved parameters/' + str(model_name) + '_' + '-'.join(
    [str(i) for i in hidden_dim]) + '_n' + str(train_size) + f'SNR{SNR}dB Tx{N}Nr{K}M{M}'
# 是否预加载模型
if load_model:
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['net'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if not load_learning_rate_from_saved_model:
        for param_group in optimizer.param_groups:
            param_group['lr'] = learning_rate   # 如果不加载学习率，就将优化器中的学习率设置为上面设定的learning rate

for i_epoch in range(num_epoch):

    model.train()
    loss_list = list()
    # HierFormer 对于M泛化时如果一个batch含有不同的M会梯度爆炸，所以换了训练方式
    if model_name == 'HierFormer':
        NM = train_mask.sum(1)[:, 0, 0, 0].to(torch.int)
        for nm in np.random.permutation(range(M_min_seen,M_max_seen + 1)):
            idx = (nm == NM)
            batch_id_iter, num_iter = get_batch_iter(int(idx.sum()), batch_size)
            for batch_id in batch_id_iter:
                batch_input = get_batch(train_set[idx,:nm,:nm],batch_id)
                pred = model(batch_input.transpose(1, 2))  # batch_input.shape (batch_size K,M,S, 2)
                pred = normalize_precoder_CB(pred, Pt, allocation)  # output (batch_size, M,K,S, 2)
                loss = CB_loss(batch_input, pred, sigma2, device)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    else:
        batch_id_iter, num_iter = get_batch_iter(train_size, batch_size)
        for batch_id in batch_id_iter:
            batch_input = get_batch(train_set, batch_id)
            batch_mask = get_batch(train_mask,batch_id)
            batch_pred = model(batch_input.transpose(1,2),batch_mask) # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_precoder_CB(batch_pred, Pt, allocation) # output (batch_size, M,K,S, 2)
            loss = CB_loss(batch_input, batch_pred, sigma2,device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.detach().cpu().numpy() * len(batch_id))

        scheduler.step()

    if i_epoch % 1 == 0:
        model.eval()
        print('*' * 40)
        print('epoch: ' + str(i_epoch))
        # with torch.no_grad():
        #     NM = test_mask.sum(1)[:, 0, 0, 0].to(torch.int)
        #
        #     for nm in unseen_list:
        #         idx = (nm == NM)
        #         with torch.no_grad():
        #             model.eval()
        #             pred = model(test_set[idx].transpose(1,2), test_mask[idx])
        #             pred = normalize_precoder_CB(pred, Pt, allocation)
        #             neg_rate = -1 * CB_loss(test_set[idx], pred, sigma2, device).detach()
        #             SE_ratio = neg_rate.cpu().numpy() / np.mean(R_test_set[idx.cpu().numpy()]) * 100
        #         print(f'unseen SE ratio M{nm}, SE Ratio {SE_ratio:.2f}%')



            # print('current learning rate: {}'.format(optimizer.param_groups[0]['lr']))
            # print('*' * 40)

state = {'net': model.state_dict(), 'optimizer': optimizer.state_dict()}
torch.save(state, model_path)

now = datetime.now()
timestamp = datetime.strftime(now, "%Y_%m_%d_%Hh%Mm%Ss")
if not os.path.exists(f'info/info_scale_M{timestamp}_{model_name}'):
    os.mkdir(f'info/info_scale_M{timestamp}_{model_name}')

info_dict = {
    "K": K,
    'Nt': N,
    'Pt': Pt,
    'sigma2': sigma2,
    "ModelName": model_name,
    'NumEpoch': num_epoch,
    'HiddenDim': hidden_dim,
    'LearningRate': learning_rate,
    'TrainingSize': train_size,
    'BatchSize': batch_size,

}

print('*'*40)
print('泛化性测试')

NM = test_mask.sum(1)[:,0,0,0].to(torch.int)
for nm in range(M_min,M_max+1):
    idx = (nm==NM)
    with torch.no_grad():
        model.eval()
        if model_name == 'HierFormer':
            pred = model(test_set[idx,:nm,:nm].transpose(1, 2))
            pred = normalize_precoder_CB(pred, Pt, allocation)
            neg_rate = -1 * CB_loss(test_set[idx,:nm,:nm], pred, sigma2, device).detach()
        else:
            pred = model(test_set[idx].transpose(1,2), test_mask[idx])
            pred = normalize_precoder_CB(pred, Pt, allocation)
            neg_rate = -1 * CB_loss(test_set[idx], pred, sigma2, device).detach()
        SE_ratio = float(neg_rate.cpu().numpy()/np.mean(R_test_set[idx.cpu().numpy()]))*100
        print(f'M {nm:2d}\t',end='')
        print(f'{SE_ratio:.2f}%')
        info_dict[f"M {nm}"] = SE_ratio

with open(f'info/info_scale_M{timestamp}_{model_name}/info_dict.json','w',encoding='utf-8') as f:
    json.dump(info_dict,f,indent=2)


