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
S = 4  # ONLY used for MIMO
M = 3  # ONLY used for CB
SC = 8  # ONLY used for WideBand MISO

SNR = 10  # SNR in dB

sigma2 = 1
Pt = (10 ** (SNR / 10))
PathLossPt = 1
PathLossSigma2 = 1e-5
########################### hyper-parameters ##########################################

num_epoch = 100
learning_rate = 5e-3

input_dim = 2
hidden_dim = [64,64,64]
output_dim = 2

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
loss_list_MIMO, loss_list_MISO, loss_list_CB, loss_list_WBMISO ,loss_list_MCPA= [], [], [], [],[]

# Samples = {"MISO": 2000,
#            "WBMISO": 100,
#            "CB": 2000,
#            "MIMO": 100,
#            'MCPA':10}
Samples = {"MISO": 1000,
           "WBMISO": 0,
           "CB": 1000,
           "MIMO": 0,
           'MCPA':0}
MODULE_RECIPES = {
    "MISO": get_module_recipe("MISO"),
    "WBMISO": get_module_recipe("WBMISO"),
    "CB": get_module_recipe("CB"),
    "MIMO": get_module_recipe("MIMO"),
    "MCPA": get_module_recipe("MCPA"),
}
num_batch = 16

# ###################################### load data #######################################
def convert2tensor(train_path, test_path, train_size):
    data_set, test_set = sio.loadmat(train_path), sio.loadmat(test_path)
    if train_size>0:
        X_train = data_set['H_mat'][:train_size]
        X_train, *_ = channel2data(X_train)
    else:
        X_train = None

    X_test, Y_test, R_test = test_set['H_mat'], test_set['V_mat'], test_set['rate_mat']
    X_test, Y_test = channel2data(X_test, Y_test)
    return X_train, X_test, Y_test, R_test


# ###################   load MISO data set ##################

train_path = f'data/train_set_MISO4000_N{N}_K{K}_SNR{SNR}dB.mat'
test_path = f'data/test_set_MISO400_N{N}_K{K}_SNR{SNR}dB.mat'
MISO_H_train, MISO_H_test, MISO_V_test, MISO_R_test = convert2tensor(train_path, test_path, Samples['MISO'])
print(f'wmmse rate MISO {MISO_R_test.mean()}')
MISO_H_train, MISO_H_test, MISO_V_test = send2device(device, MISO_H_train, MISO_H_test, MISO_V_test)
MISO_R = float(MISO_R_test.mean())

################## load Wideband MU-MISO data set ##########

train_path = f'data/train_set_WBMISO4000K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
test_path = f'data/test_set_WBMISO400K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
WBMISO_H_train, WBMISO_H_test, WBMISO_V_test, WBMISO_R_test = convert2tensor(train_path, test_path,Samples['WBMISO'])
print(f'wmmse rate WBMISO {WBMISO_R_test.mean()}')
WBMISO_H_train, WBMISO_H_test, WBMISO_V_test = send2device(device, WBMISO_H_train, WBMISO_H_test, WBMISO_V_test)
WBMISO_R = float(WBMISO_R_test.mean())

##################   load CB data set  ####################

train_path = f'data/train_set_SV_CB10000_Nt{N}K{K}M{M}.mat'
test_path = f'data/test_set_SV_CB400_Nt{N}K{K}M{M}.mat'
CB_H_train, CB_H_test, CB_V_test, CB_R_test = convert2tensor(train_path, test_path,Samples['CB'])
print(f'wmmse rate CB {CB_R_test.mean()}')
CB_H_train, CB_H_test, CB_V_test = send2device(device, CB_H_train, CB_H_test, CB_V_test)
CB_R = float(CB_R_test.mean())

# ###################   load MIMO data set ##################

train_path = f'data/train_set_MIMOSV10000_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'
test_path = f'data/test_set_MIMOSV400_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'

MIMO_H_train, MIMO_H_test, MIMO_V_test, MIMO_R_test = convert2tensor(train_path, test_path,Samples['MIMO'])
# MIMO_V_test = MIMO_V_test.permute(0,2,1,3)
print(f'wmmse rate MIMO {MIMO_R_test.mean()}')
MIMO_H_train, MIMO_H_test, MIMO_V_test = send2device(device, MIMO_H_train, MIMO_H_test, MIMO_V_test)
MIMO_R = float(MIMO_R_test.mean())

train_path = f'data/train_set_MCPA4000_Nt{N}K{K}M{M}_new.mat'
test_path = f'data/test_set_MCPA400_Nt{N}K{K}M{M}_new.mat'
PA_H_train,PA_H_test,PA_V_test,PA_R_test = convert2tensor(train_path,test_path,Samples['MCPA'])
print(f'wmmse rate MCPA {PA_R_test.real.mean()}')
PA_H_train,PA_H_test,PA_V_test = send2device(device,PA_H_train,PA_H_test,PA_V_test)
PA_R = float(abs(PA_R_test).mean())

##################    tokenizer    ########################


# Define the token and token representations
# For naive attention sub-layer, the shape of input should be (BS, * , #TOKEN, #Feature,#Channel)
# For nested attention sub-layer, the shape of input should be (BS, * , #SubSets, #TOKEN_in_SubSets, #Feature,#Channel)

################################## load model ############################################

model = PEMoFormer([input_dim] + hidden_dim + [output_dim], 1, is_softmax=False)
# model = CB_Transformer_v2([input_dim]+hidden_dim+[output_dim],1)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.9)
model.to(device)

load_model = False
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

############################# Begin Training ##############################################


for i_epoch in range(num_epoch):

    model.train()
    loss_list = []
    Batch_iter = {}
    for key,value in Samples.items():
        if value>0:
            Batch_iter[key],_ = get_batch_iter(value, value//num_batch)

    for  i in range(num_batch):

        if 'MISO' in Samples.keys() and Samples['MISO']>0:

            batch_input = get_batch(MISO_H_train, next(Batch_iter['MISO']))
            batch_pred = model(batch_input, MODULE_RECIPES['MISO'])  # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
            batch_pred = batch_pred.transpose(-2, -3)
            loss_list.append(SE_MAX_MISO(batch_input, batch_pred, sigma2) )

        if 'WBMISO' in Samples.keys() and Samples['WBMISO']>0:
            batch_input = get_batch(WBMISO_H_train, next(Batch_iter['WBMISO']))
            batch_pred = model(batch_input, MODULE_RECIPES['WBMISO'])  # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,N, 2)
            batch_pred = batch_pred.transpose(-2, -3)
            loss_list.append(SE_MAX_WBMISO(batch_input, batch_pred, sigma2) )

        if 'CB' in Samples.keys() and Samples['CB']>0:
            batch_input = get_batch(CB_H_train, next(Batch_iter['CB']))
            batch_pred = model(batch_input.transpose(1, 2), MODULE_RECIPES['CB'])  #transpose is essential here
            batch_pred = normalize_perBS_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
            loss_list.append(SE_MAX_CB(batch_input, batch_pred, sigma2) )

        if 'MIMO' in Samples.keys() and Samples['MIMO']>0:
            batch_input = get_batch(MIMO_H_train, next(Batch_iter['MIMO']))
            batch_pred = model(batch_input, MODULE_RECIPES['MIMO'])  # batch_input.shape (batch_size K,M,S, 2)
            batch_pred = batch_pred.permute(0, 3, 1, 2, 4)
            batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
            loss_list.append(SE_MAX_MIMO(batch_input, batch_pred, sigma2))

        if 'MCPA' in Samples.keys() and Samples['MCPA']>0:
            batch_input = get_batch(PA_H_train, next(Batch_iter['MCPA']))
            batch_pred = model(batch_input.transpose(1,2), MODULE_RECIPES['MCPA'])
            batch_pred = normalize_MCPA(batch_pred, Pt=Pt) # 注意，因为考虑了大尺度，Pt和sigma2和其他场景会不一样
            loss_list.append (SE_MAX_MCPA(batch_input, batch_pred, sigma2=sigma2))



        loss = sum(loss_list)
        loss_list = []
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    scheduler.step()

    if i_epoch % 1 == 0:
        model.eval()
        print('*' * 40)
        print('epoch: ' + str(i_epoch))
        with torch.no_grad():
            #######################      Test MISO    ##############################
            if Samples['MISO']>0:
                pred = model(MISO_H_test, MODULE_RECIPES['MISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MISO(MISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                # pred = model(MISO_H_train, MODULE_RECIPES['MISO'])
                # pred = pred.transpose(-2, -3)
                # pred = normalize_total_constraint(pred, Pt)
                # neg_rate = SE_MAX_MISO(MISO_H_train, pred, sigma2)
                # dr_train = -neg_rate.detach()

                print('Data rate in MU-MISO system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / MISO_R_test.mean()) * 100))
                loss_list_MISO.append(dr_test.cpu().numpy())

            #######################      Test WB MISO    ##############################
            if Samples['WBMISO']>0:
                pred = model(WBMISO_H_test, MODULE_RECIPES['WBMISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_WBMISO(WBMISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                # pred = model(WBMISO_H_train, MODULE_RECIPES['WBMISO'])
                # pred = pred.transpose(-2, -3)
                # pred = normalize_total_constraint(pred, Pt)
                # neg_rate = SE_MAX_WBMISO(WBMISO_H_train, pred, sigma2)
                # dr_train = -neg_rate.detach()

                print('Data rate in WB-MISO system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / WBMISO_R_test.mean()) * 100))
                loss_list_WBMISO.append(dr_test.cpu().numpy())

            ##########################   Test CB   ################################
            if Samples['CB']>0:
                pred = model(CB_H_test.transpose(1, 2), MODULE_RECIPES['CB'])
                pred = normalize_perBS_constraint(pred, Pt)
                neg_rate = SE_MAX_CB(CB_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                # pred = model(CB_H_train.transpose(1, 2), MODULE_RECIPES['CB'])
                # pred = normalize_perBS_constraint(pred, Pt)
                # neg_rate = SE_MAX_CB(CB_H_train, pred, sigma2)
                # dr_train = -neg_rate.detach()

                print('Data rate in CB system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / CB_R_test.mean()) * 100))
                loss_list_CB.append(dr_test.cpu().numpy())

            ##########################    Test MIMO   ############################
            if Samples['MIMO']>0:
                pred = model(MIMO_H_test, MODULE_RECIPES['MIMO'])
                pred = pred.permute(0, 3, 1, 2, 4)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MIMO(MIMO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                # pred = model(MIMO_H_train, MODULE_RECIPES['MIMO'])
                # pred = pred.permute(0, 3, 1, 2, 4)
                # pred = normalize_total_constraint(pred, Pt)
                # neg_rate = SE_MAX_MIMO(MIMO_H_train, pred, sigma2)
                # dr_train = -neg_rate.detach()

                print('Data rate in MU-MIMO system, test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / MIMO_R_test.mean()) * 100))
                loss_list_MIMO.append(dr_test.cpu().numpy())

            ######################## MCPA ###########################################

            if Samples['MCPA']>0:
                pred = model(PA_H_test.transpose(1,2), MODULE_RECIPES['MCPA'])  # batch_input.shape (batch_size K,M,S, 2)
                pred = normalize_MCPA(pred, Pt=Pt)
                neg_rate = SE_MAX_MCPA(PA_H_test, pred, sigma2=sigma2)
                dr_test = -neg_rate.detach()

                # pred = model(PA_H_train, MODULE_RECIPES['MCPA'])  # batch_input.shape (batch_size K,M,S, 2)
                # pred = normalize_MCPA(pred, Pt=PathLossPt)
                # neg_rate = SE_MAX_MCPA(PA_H_train, pred, sigma2=PathLossSigma2)
                # dr_train = -neg_rate.detach()

                print('Data rate in MCPA system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / PA_R_test.mean()) * 100))
                loss_list_MCPA.append(dr_test.cpu().numpy())

        print('current learning rate: {}'.format(optimizer.param_groups[0]['lr']))
        print('*' * 40)

state = {'net': model.state_dict(), 'optimizer': optimizer.state_dict()}
torch.save(state, model_path)

now = datetime.now()
timestamp = datetime.strftime(now, "%Y_%m_%d_%Hh%Mm%Ss")
if not os.path.exists(f'info/info_{timestamp}'):
    os.mkdir(f'info/info_{timestamp}')

info_dict = {
    "K": K,
    'Nt': N,
    "NR": S,
    'Pt': Pt,
    'sigma2': sigma2,
    "ModelName": "PE-MoFormer",
    'NumEpoch': num_epoch,
    'HiddenDim': hidden_dim,
    'LearningRate': learning_rate,
    'TrainSamples':Samples
}

loss_path = f'info/info_{timestamp}/' + 'loss_unsupervised_' + '_'.join(
    [str(i) for i in hidden_dim]) \
             + f'SNR{SNR}dBTx{N}Nr{K}S{S}'

sio.savemat(loss_path, {
    'MIMO': loss_list_MIMO,
    'MIMO_perfect': MIMO_R_test.mean(),
    'MISO': loss_list_MISO,
    'MISO_perfect': MISO_R_test.mean(),
    'CB': loss_list_CB,
    'CB_perfect': CB_R_test.mean(),
    'WBMISO': loss_list_WBMISO,
    'WBMISO_perfect': WBMISO_R_test.mean(),
})

info_dict['MaxDateRate_MIMO'] = float(np.max(loss_list_MIMO)) if loss_list_MIMO else None
info_dict['MaxDateRate_MISO'] = float(np.max(loss_list_MISO)) if loss_list_MISO else None
info_dict['MaxDateRate_CB'] = float(np.max(loss_list_CB)) if loss_list_CB else None
info_dict['MaxDateRate_WBMISO'] = float(np.max(loss_list_WBMISO)) if loss_list_WBMISO else None
info_dict['MaxDateRate_MCPA'] = float(np.max(loss_list_MCPA)) if loss_list_MCPA else None

with open(f'info/info_{timestamp}/info_dict.json', 'w', encoding='utf-8') as f:
    json.dump(info_dict, f, indent=2)
