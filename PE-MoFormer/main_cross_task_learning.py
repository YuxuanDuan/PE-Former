import torch.optim as optim
import json

# from EdgeHetGNN import SumEdgeHetGNN
# from Transformer import Decoder_Nested
# from Tranformer_v2 import Decoder_Nested_v2
# from Transformer_2D import Transformer_2D
# from HierFormer import HierFormer

from PEMoFormer import PEMoFormer
from module_recipe import get_module_recipe
from datetime import datetime
from utils import *
from data_process import *
import os

# ###########################  parameters of environment #################################
K = 8
N = 64
S = 4 # used for MIMO num of ANs at each UE
M = 3 # used for CB
SC = 8 # used for WB-MISO

SNR = 10  # SNR in dB

sigma2 = 1
Pt = (10 ** (SNR / 10))

PathLossPt = 1
PathLossSigma2 = 1e-5
########################### hyper-parameters ##########################################
train_size = 40
batch_size = 10
num_epoch = 100
learning_rate = 5e-4

input_dim = 2
hidden_dim = [32,32,32]
output_dim = 2

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
loss_list = []
load_model = False # choose whether u need pre-training, if false, no pre-training is used
# if true, u need to pre-train a PE-Moformer using mixtraining.py to get a model
# To test cross-task learning ability , the samples using in pre-training and finetuning are
# from different tasks.

# 预训练的样本配置
# Samples = {"MISO": 100,
#            "WBMISO": 50,
#            "CB": 100,
#            "MIMO": 20,
#            'MCPA':10}
Samples = {"MISO": 1000,
           "WBMISO": 0,
           "CB": 1000,
           "MIMO": 0,
           'MCPA':0}

FineTuneTask = 'MIMO'
MODULE_RECIPES = {
    'MIMO': get_module_recipe('MIMO'),
    'MISO': get_module_recipe('MISO'),
    'CB': get_module_recipe('CB'),
    'WBMISO': get_module_recipe('WBMISO'),
}

# ###################################### load data #######################################
def convert2tensor(train_path,test_path):
    data_set, test_set = sio.loadmat(train_path), sio.loadmat(test_path)
    X_train = data_set['H_mat'][:train_size]
    X_train, *_ = channel2data(X_train)

    X_test, Y_test, R_test = test_set['H_mat'], test_set['V_mat'], test_set['rate_mat']
    X_test, Y_test = channel2data(X_test, Y_test)
    return X_train, X_test, Y_test, R_test

# ###################   load MIMO data set ##################
if FineTuneTask == 'MIMO':
    train_path = f'data/train_set_MIMOSV100_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'
    test_path = f'data/test_set_MIMOSV2000_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'
    MIMO_H_train,MIMO_H_test,MIMO_V_test,MIMO_R_test = convert2tensor(train_path,test_path)
    # MIMO_V_test = MIMO_V_test.permute(0,2,1,3)
    print(f'wmmse rate MIMO {MIMO_R_test.mean()}')
    MIMO_H_train,MIMO_H_test,MIMO_V_test = send2device(device,MIMO_H_train,MIMO_H_test,MIMO_V_test)
    MIMO_R =  float(MIMO_R_test.mean())

# ###################   load MISO data set ##################
if FineTuneTask == 'MISO':
    train_path = f'data/train_set_MISO100_N{N}_K{K}_SNR{SNR}dB.mat'
    test_path = f'data/test_set_MISO2000_N{N}_K{K}_SNR{SNR}dB.mat'
    MISO_H_train,MISO_H_test,MISO_V_test,MISO_R_test = convert2tensor(train_path,test_path)
    print(f'wmmse rate MISO {MISO_R_test.mean()}')
    MISO_H_train,MISO_H_test,MISO_V_test = send2device(device,MISO_H_train,MISO_H_test,MISO_V_test)
    MISO_R =  float(MISO_R_test.mean())

# ##################   load CB data set  ####################
if FineTuneTask == 'CB':
    train_path = f'data/train_set_CB100_Nt{N}K{K}M{M}.mat'
    test_path = f'data/test_set_CB2000_Nt{N}K{K}M{M}.mat'
    CB_H_train,CB_H_test,CB_V_test,CB_R_test = convert2tensor(train_path,test_path)
    print(f'wmmse rate CB {CB_R_test.mean()}')
    CB_H_train,CB_H_test,CB_V_test = send2device(device,CB_H_train,CB_H_test,CB_V_test)
    CB_R = float(CB_R_test.mean())

if FineTuneTask == 'WBMISO':
    train_path = f'data/train_set_WBMISO100K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
    test_path = f'data/test_set_WBMISO2000K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
    WBMISO_H_train, WBMISO_H_test, WBMISO_V_test, WBMISO_R_test = convert2tensor(train_path, test_path)
    print(f'wmmse rate WBMISO {WBMISO_R_test.mean()}')
    WBMISO_H_train, WBMISO_H_test, WBMISO_V_test = send2device(device, WBMISO_H_train, WBMISO_H_test, WBMISO_V_test)
    WBMISO_R = float(WBMISO_R_test.mean())


##################    tokenizer    ########################


# Define the token and token representations
# For naive attention sub-layer, the shape of input should be (BS, * , #TOKEN, #Feature,#Channel)
# For nested attention sub-layer, the shape of input should be (BS, * , #SubSets, #TOKEN_in_SubSets, #Feature,#Channel)

################################## load model ############################################

model = PEMoFormer([input_dim]+hidden_dim+[output_dim],1,is_softmax=False)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)
model.to(device)



load_learning_rate_from_saved_model = False
model_path = 'MixTraining/' + "".join([k+str(v) for k,v in Samples.items()]) + '_'.join(
    [str(i) for i in hidden_dim])  + f'SNR{SNR}dBTx{N}Nr{K}S{S}'

if load_model:
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['net'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if not load_learning_rate_from_saved_model:
        for param_group in optimizer.param_groups:
            param_group['lr'] = learning_rate

print('Begin re-training.')
############################# Begin Training ##############################################


for i_epoch in range(num_epoch):

    model.train()
    batch_id_iter, num_iter = get_batch_iter(train_size, batch_size)

    for batch_id in batch_id_iter:
        if FineTuneTask == 'MIMO':
            batch_input = get_batch(MIMO_H_train, batch_id)
            batch_pred = model(batch_input, MODULE_RECIPES['MIMO']) # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = batch_pred.permute(0,3,1,2,4)
            batch_pred = normalize_total_constraint(batch_pred, Pt) # output (batch_size, M,K,S, 2)
            loss= SE_MAX_MIMO(batch_input, batch_pred, sigma2)

        elif FineTuneTask == 'MISO':
            batch_input = get_batch(MISO_H_train, batch_id)
            batch_pred = model(batch_input, MODULE_RECIPES['MISO'])  # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
            batch_pred = batch_pred.transpose(-2,-3)
            loss = SE_MAX_MISO(batch_input, batch_pred, sigma2)

        elif FineTuneTask == 'CB':
            batch_input = get_batch(CB_H_train, batch_id)
            batch_pred = model(batch_input.transpose(1,2), MODULE_RECIPES['CB'])  #transpose is essential here
            batch_pred = normalize_perBS_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
            loss = SE_MAX_CB(batch_input, batch_pred, sigma2)

        elif FineTuneTask == 'WBMISO':
            batch_input = get_batch(WBMISO_H_train, batch_id)
            batch_pred = model(batch_input, MODULE_RECIPES['WBMISO'])  # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,N, 2)
            batch_pred = batch_pred.transpose(-2,-3)
            loss = SE_MAX_WBMISO(batch_input, batch_pred, sigma2)


        else:
            raise NotImplementedError

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    scheduler.step()

    if i_epoch % 1 == 0:
        model.eval()
        print('*' * 40)
        print('epoch: ' + str(i_epoch))
        with torch.no_grad():
            if FineTuneTask == 'MIMO':
                pred = model(MIMO_H_test, MODULE_RECIPES['MIMO'])
                pred = pred.permute(0, 3, 1, 2, 4)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MIMO(MIMO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                pred = model(MIMO_H_train[0: 2000], MODULE_RECIPES['MIMO'])
                pred = pred.permute(0, 3, 1, 2, 4)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MIMO(MIMO_H_train[0: 2000, :], pred, sigma2)
                dr_train = -neg_rate.detach()

                print('Data rate in MU-MIMO system, test set: {}[{:.2f}%], training set: {}'.format(
                    dr_test,float(dr_test.cpu() / MIMO_R_test.mean()) * 100, dr_train))
                loss_list.append(dr_test.cpu().numpy())

            if FineTuneTask == 'MISO':
                pred = model(MISO_H_test, MODULE_RECIPES['MISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MISO(MISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                pred = model(MISO_H_train[0: 2000], MODULE_RECIPES['MISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MISO(MISO_H_train[0: 2000, :], pred, sigma2)
                dr_train = -neg_rate.detach()

                print('Data rate in MU-MISO system, test set: {}[{:.2f}%], training set: {}'.format(
                    dr_test,float(dr_test.cpu() / MISO_R_test.mean()) * 100, dr_train))
                loss_list.append(dr_test.cpu().numpy())

            if FineTuneTask == 'CB':
                pred = model(CB_H_test.transpose(1,2), MODULE_RECIPES['CB'])
                pred = normalize_perBS_constraint(pred, Pt)
                neg_rate = SE_MAX_CB(CB_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                pred = model(CB_H_train[0: 2000].transpose(1,2), MODULE_RECIPES['CB'])
                # pred = pred.permute(0, 3, 1, 2, 4) ###############
                pred = normalize_perBS_constraint(pred, Pt)
                neg_rate = SE_MAX_CB(CB_H_train[0: 2000], pred, sigma2)
                dr_train = -neg_rate.detach()

                print('Data rate in CB system, test set: {}[{:.2f}%], training set: {}'.format(
                    dr_test,float(dr_test.cpu() / CB_R_test.mean()) * 100,dr_train))
                loss_list.append(dr_test.cpu().numpy())

            if FineTuneTask == 'WBMISO':
                pred = model(WBMISO_H_test, MODULE_RECIPES['WBMISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_WBMISO(WBMISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                pred = model(WBMISO_H_train[0: 2000], MODULE_RECIPES['WBMISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_WBMISO(WBMISO_H_train[0: 2000, :], pred, sigma2)
                dr_train = -neg_rate.detach()

                print('Data rate in WB-MISO system, test set: {}[{:.2f}%], training set: {}'.format(
                    dr_test,float(dr_test.cpu() / WBMISO_R_test.mean()) * 100, dr_train))
                loss_list.append(dr_test.cpu().numpy())

        print('current learning rate: {}'.format(optimizer.param_groups[0]['lr']))
        print('*' * 40)

if load_model:
    loss_path = f'Finetune/Tune_on{FineTuneTask}_based on {"".join([k+str(v) for k,v in Samples.items()])}_TSample{train_size}_{"_".join([str(i) for i in hidden_dim])}.mat'
    sio.savemat(loss_path, {'loss_list_pretrain': loss_list})
else:
    loss_path = f'Finetune/DirectTrain_on{FineTuneTask}_TSample{train_size}_{"_".join([str(i) for i in hidden_dim])}.mat'
    sio.savemat(loss_path, {'loss_list_direct': loss_list})
