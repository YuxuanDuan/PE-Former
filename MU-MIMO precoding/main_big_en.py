import torch.optim as optim
import json
from EdgeGCN import EdgeGCN
from PE_Former_MU_MIMO import PE_Former_MU_MIMO
from Transformer_2D import  TwoD_Gformer
from HierFormer_new import HierFormer
from Transformer_1D import OneDimension_Transformer
from datetime import datetime
from utils import *
from data_process import *
import os
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('-n','--name', type=str, default=None)
args = parser.parse_args()

# parameters of environment
K = 8 # NUMS OF USERS
M = 64 # NUMS OF BS ANTENNAS
S = 4 # NUMS OF USER ANTENNAS
L = 15 # nums of paths
beta = [1] * K
SNR = 10  # SNR in dB
allocation = 'non-uniform'
unit_quantity = 'noise'
channel_model = 'SV' # Ray or SV
if unit_quantity == 'power':   # 如果单位化的是功率，即Pt = 1
    Pt = 1
    sigma2 = 1 / (10 ** (SNR / 10))
elif unit_quantity == 'noise':
    sigma2 = 1
    Pt = (10 ** (SNR / 10))


train_size = 4000
batch_size = 32
num_epoch = 100
model_name = 'PE-Former' if args.name is None else args.name
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

###################################### load data ########################################

data_path = f'data set/train_set_MIMOSV40000_SNR{SNR}dBNt{M}Nr{K}S{S}.mat'
test_path = f'data set/test_set_MIMOSV2000_SNR{SNR}dBNt{M}Nr{K}S{S}.mat'


data_set = sio.loadmat(data_path)
H_train_set = data_set['H_mat'][:train_size]
V_train_set = data_set['H_mat'][:train_size]
train_set, train_label_set = channel2data(H_train_set, V_train_set)

data = sio.loadmat(test_path)
H_test_set, V_test_set, R_test_set = data['H_mat'], data['V_mat'], data['rate_mat']
V_test_set = np.transpose(V_test_set,(0,2,1,3))
test_set, test_label_set = channel2data(H_test_set, V_test_set)
print(f'wmmse rate {R_test_set.mean()}')
train_set = train_set.to(device)
train_label_set = train_label_set.to(device)
test_set = test_set.to(device)
test_label_set = test_label_set.to(device)


num_runs = 5 # simulate independently for five times
all_dr_train_list = []  # 存储5次运行的训练集结果
all_dr_test_list = []    # 存储5次运行的测试集结果

for _ in range(num_runs):
    dr_train_list = []
    dr_test_list = []
    ################################## load model ############################################
    if model_name in {'EdgeGCN'}:
        input_dim = 2
        hidden_dim =[64,64,64,64]
        output_dim = 2
        if model_name == 'EdgeGCN':
            model = EdgeGCN([input_dim]+hidden_dim+[output_dim])
    elif model_name == 'PE-Former':
        input_dim = 2
        hidden_dim = [32,32,32]
        output_dim = 2
        model = PE_Former_MU_MIMO([input_dim]+hidden_dim+[output_dim],1,is_softmax=False)
    elif model_name == '2D-Former':
        input_dim = 2
        hidden_dim = [32,32,32]
        output_dim = 2
        model = TwoD_Gformer([input_dim]+hidden_dim+[output_dim],dk_ratio=1.0)
    elif model_name == 'HPE-Former':
        input_dim = 2
        hidden_dim = [16,16,16]
        output_dim = 2
        model = HierFormer([input_dim]+hidden_dim+[output_dim],M)
    elif model_name == '1D-Former':
        input_dim = 2
        hidden_dim = [32,32,32]
        output_dim = 2
        model = OneDimension_Transformer([input_dim] + hidden_dim + [output_dim], M * S)
    model.to(device)

    if model_name == 'HierFormer':
        learning_rate = 5e-4
    else:
        learning_rate = 2e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)

    load_model = False
    load_learning_rate_from_saved_model = False
    model_path = 'saved parameters/' + str(model_name) + '_' + '-'.join(
        [str(i) for i in hidden_dim]) + '_n' + str(train_size) + f'SNR{SNR}dBTx{M}Nr{K}S{S}channel{channel_model}'
    # 是否预加载模型
    if load_model:
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if not load_learning_rate_from_saved_model:
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate   # 如果不加载学习率，就将优化器中的学习率设置为上面设定的learning rate


    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params}')

    for i_epoch in range(num_epoch):

        model.train()
        batch_id_iter, num_iter = get_batch_iter(train_size, batch_size)
        loss_list = list()

        for batch_id in batch_id_iter:
            batch_input = get_batch(train_set, batch_id)
            batch_label = get_batch(train_label_set, batch_id)
            batch_pred = model(batch_input) # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_precoder(batch_pred, Pt, allocation) # output (batch_size, M,K,S, 2)
            loss = unsupervised_criterion_mimo(batch_input, batch_pred, sigma2,device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.detach().cpu().numpy() * len(batch_id))

        scheduler.step()

        if i_epoch % 1 == 0:
            model.eval()
            print('*' * 40)
            print('epoch: ' + str(i_epoch))
            with torch.no_grad():
                pred = model(test_set)
                pred = normalize_precoder(pred, Pt, allocation)
                neg_rate = unsupervised_criterion_mimo(test_set, pred, sigma2,device)
                dr_test = -neg_rate.detach()

                pred = model(train_set[0: test_set.shape[0], :])
                pred = normalize_precoder(pred, Pt, allocation)
                neg_rate = unsupervised_criterion_mimo(train_set[0: test_set.shape[0], :], pred, sigma2, device)
                dr_train = -neg_rate.detach()

            print('negative data rate of pre-coder matrix, test set: {}, training set: {}'.format(
                dr_test, dr_train))
            dr_test_list.append(dr_test.cpu().numpy())
            dr_train_list.append(dr_train.cpu().numpy())

            print('current learning rate: {}'.format(optimizer.param_groups[0]['lr']))
            print('*' * 40)

    state = {'net': model.state_dict(), 'optimizer': optimizer.state_dict()}
    torch.save(state, model_path)

    # 保存每次运行的结果
    all_dr_train_list.append(dr_train_list)
    all_dr_test_list.append(dr_test_list)

now = datetime.now()
timestamp = datetime.strftime(now, "%Y_%m_%d_%Hh%Mm%Ss")
if not os.path.exists(f'info/info_{timestamp}_{model_name}'):
    os.mkdir(f'info/info_{timestamp}_{model_name}')

info_dict = {
    "K": K,
    'Nt': M,
    "NR":S,
    'Pt': Pt,
    'sigma2': sigma2,
    "ModelName": model_name,
    'NumEpoch': num_epoch,
    'HiddenDim': hidden_dim,
    'LearningRate': learning_rate,
    'TrainingSize': train_size,
    'BatchSize': batch_size,
    "channel":channel_model
}

loss_path = f'info/info_{timestamp}_{model_name}/' + 'loss_unsupervised_' + str(model_name) + '_' + '-'.join(
    [str(i) for i in hidden_dim]) \
            + '_n' + str(train_size) + '_K' + str(K) + '.mat'

sio.savemat(loss_path, {
    'dr_train': all_dr_train_list,
    'dr_test': all_dr_test_list,
    'dr_perfect': R_test_set.mean(),
    'num_epochs': num_epoch,
    'num_runs': num_runs
})


info_dict['MaxTrainDateRate'] = float(np.max(dr_train_list))
info_dict['MaxTestDateRate'] = float(np.max(dr_test_list))
with open(f'info/info_{timestamp}_{model_name}/info_dict.json', 'w', encoding='utf-8') as f:
    json.dump(info_dict, f, indent=2)
