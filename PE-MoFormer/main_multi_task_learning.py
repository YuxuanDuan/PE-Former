import torch.optim as optim
import json
from PEMoFormer import PEMoFormer
from module_recipe import get_module_recipe
from datetime import datetime
from utils import *
from data_process import *
import os

# ###########################  parameters of environment #################################
K = 8
N = 64
S = 4 # ONLY used for MIMO
M = 3 # ONLY used for CB
SC = 8 # ONLY used for WideBand MISO
N_D2D = 50 # ONLY used for D2D PC

SNR = 10  # SNR in dB

sigma2 = 1
Pt = (10 ** (SNR / 10))


########################### hyper-parameters ##########################################
train_size = 4000 # Can be lower than 4000
batch_size = 32
num_epoch =100
learning_rate = 2e-3

input_dim = 2 # If input and output dims are different for all tasks, unify them using pre/post- processing modules before using the PE-MoFormer
hidden_dim = [32,32,32]
output_dim = 2

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
loss_list_MIMO, loss_list_MISO,loss_list_MISO_model_driven, loss_list_CB,loss_list_WBMISO,loss_list_MCPA, loss_list_D2DPC, \
    loss_list_CHEST,loss_list_SIGDET = [],[],[],[],[],[],[],[],[]


SeenTasks= ['CB','MISO','MIMO','WBMISO','MCPA','D2DPC','MISO_ModelDriven']# 'CHEST','SIGDET'
MODULE_RECIPES = {task_name: get_module_recipe(task_name) for task_name in SeenTasks}


# ###################################### load data #######################################
def convert2tensor(train_path,test_path):
    data_set, test_set = sio.loadmat(train_path), sio.loadmat(test_path)
    X_train = data_set['H_mat'][:train_size]
    X_test, Y_test, R_test = test_set['H_mat'], test_set['V_mat'], test_set['rate_mat']

    X_train, *_ = channel2data(X_train)
    X_test, Y_test = channel2data(X_test, Y_test)
    return X_train, X_test, Y_test, R_test

# ###################   load MIMO data set ##################
train_path = f'data/train_set_MIMOSV4000_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'
test_path = f'data/test_set_MIMOSV2000_SNR{SNR}dBNt{N}Nr{K}S{S}.mat'

MIMO_H_train,MIMO_H_test,MIMO_V_test,MIMO_R_test = convert2tensor(train_path,test_path)
print(f'wmmse rate MIMOSV {MIMO_R_test.mean()}')
MIMO_H_train,MIMO_H_test,MIMO_V_test = send2device(device,MIMO_H_train,MIMO_H_test,MIMO_V_test)
MIMO_R =  float(MIMO_R_test.mean())

# ###################   load MISO data set ##################
train_path = f'data/train_set_MISO4000_N{N}_K{K}_SNR{SNR}dB.mat'
test_path = f'data/test_set_MISO2000_N{N}_K{K}_SNR{SNR}dB.mat'
MISO_H_train,MISO_H_test,MISO_V_test,MISO_R_test = convert2tensor(train_path,test_path)
print(f'wmmse rate MISO {MISO_R_test.mean()}')
MISO_H_train,MISO_H_test,MISO_V_test = send2device(device,MISO_H_train,MISO_H_test,MISO_V_test)
MISO_R =  float(MISO_R_test.mean())

# ##################   load CB data set  ####################
train_path = f'data/train_set_CB4000_Nt{N}K{K}M{M}.mat'
test_path = f'data/test_set_CB2000_Nt{N}K{K}M{M}.mat'
CB_H_train,CB_H_test,CB_V_test,CB_R_test = convert2tensor(train_path,test_path)
print(f'wmmse rate CB {CB_R_test.mean()}')
CB_H_train,CB_H_test,CB_V_test = send2device(device,CB_H_train,CB_H_test,CB_V_test)
CB_R = float(CB_R_test.mean())

################## load Wideband MU-MISO data set ##########
train_path = f'data/train_set_WBMISO4000K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
test_path = f'data/test_set_WBMISO2000K{K}_N{N}_SC{SC}_SNR{SNR}dB.mat'
WBMISO_H_train,WBMISO_H_test,WBMISO_V_test,WBMISO_R_test = convert2tensor(train_path,test_path)
print(f'wmmse rate WBMISO {WBMISO_R_test.mean()}')
WBMISO_H_train,WBMISO_H_test,WBMISO_V_test = send2device(device,WBMISO_H_train,WBMISO_H_test,WBMISO_V_test)
WBMISO_R = float(WBMISO_R_test.mean())

# ########   load Multi-cell Power allocation data set #######
train_path = f'data/train_set_MCPA4000_Nt{N}K{K}M{M}_new.mat'
test_path = f'data/test_set_MCPA2000_Nt{N}K{K}M{M}_new.mat'
PA_H_train,PA_H_test,PA_V_test,PA_R_test = convert2tensor(train_path,test_path)
print(f'wmmse rate MCPA {PA_R_test.real.mean()}')
PA_H_train,PA_H_test,PA_V_test = send2device(device,PA_H_train,PA_H_test,PA_V_test)

PA_R = float(abs(PA_R_test).mean())


################## load D2D Power Control ###################
train_path = f'data/train_set_PC4000_TxRxPair{N_D2D}.mat'
test_path = f'data/test_set_PC2000_TxRxPair{N_D2D}.mat'
PC_H_train,PC_H_test,PC_V_test,PC_R_test = convert2tensor(train_path,test_path)
PC_H_train,PC_H_test,PC_V_test = send2device(device,PC_H_train,PC_H_test,PC_V_test)
PC_R = float(PC_R_test.mean())

##################    tokenizer    ########################


# Define the token and token representations
# For naive attention sub-layer, the shape of input should be (BS, * , #TOKEN, #Feature,#Channel)
# For nested attention sub-layer, the shape of input should be (BS, * , #SubSets, #TOKEN_in_SubSets, #Feature,#Channel)

################################## load model ############################################
num_runs = 1 # simulate independently for five times
all_dr_train_list = []  # 存储5次运行的训练集结果
all_dr_test_list = []    # 存储5次运行的测试集结果
for _ in range(num_runs):
    dr_train_list = []
    dr_test_list = []


    model = PEMoFormer([input_dim]+hidden_dim+[output_dim],1,is_softmax=False)

    # model = CB_Transformer_v2([input_dim]+hidden_dim+[output_dim],1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)
    model.to(device)


    load_model = False
    load_learning_rate_from_saved_model = False
    model_path = 'SavedModel/' + " ".join(SeenTasks) + '_'.join(
        [str(i) for i in hidden_dim]) + '_train' + str(train_size) + f'SNR{SNR}dBTx{N}Nr{K}S{S}'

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
        batch_id_iter, num_iter = get_batch_iter(train_size, batch_size)
        loss_list = []
        for batch_id in batch_id_iter:

            if 'MISO' in SeenTasks:
                batch_input = get_batch(MISO_H_train, batch_id)
                batch_pred = model(batch_input, MODULE_RECIPES['MISO'])  # batch_input.shape (batch_size K,M,S, 2)
                batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
                batch_pred = batch_pred.transpose(-2,-3)
                loss_list.append(SE_MAX_MISO(batch_input, batch_pred, sigma2) * 1 / MISO_R)

            if 'MISO_ModelDriven' in SeenTasks:
                batch_input = get_batch(MISO_H_train, batch_id)
                batch_pred = model(batch_input, MODULE_RECIPES['MISO_ModelDriven'])
                v_pred = MISO_MODEL_BASED(batch_pred.transpose(-2,-3),batch_input)# batch_input.shape (batch_size K,M,S, 2)
                v_pred = normalize_total_constraint(v_pred, Pt)  # output (batch_size, M,K,S, 2)
                loss_list.append(SE_MAX_MISO(batch_input, v_pred, sigma2) * 1 / MISO_R)

            if 'CB' in SeenTasks:
                batch_input = get_batch(CB_H_train, batch_id)
                batch_pred = model(batch_input.transpose(1,2), MODULE_RECIPES['CB'])  #transpose is essential here
                batch_pred = normalize_perBS_constraint(batch_pred, Pt)  # output (batch_size, M,K,S, 2)
                loss_list.append(SE_MAX_CB(batch_input, batch_pred, sigma2) * 1 / CB_R)

            if 'MIMO' in SeenTasks:
                batch_input = get_batch(MIMO_H_train, batch_id)
                batch_pred = model(batch_input, MODULE_RECIPES['MIMO']) # batch_input.shape (batch_size K,M,S, 2)
                batch_pred = batch_pred.permute(0,3,1,2,4)
                batch_pred = normalize_total_constraint(batch_pred, Pt) # output (batch_size, M,K,S, 2)
                loss_list.append(SE_MAX_MIMO(batch_input, batch_pred, sigma2) * 1 / MIMO_R)

            if 'WBMISO' in SeenTasks:
                batch_input = get_batch(WBMISO_H_train, batch_id)
                batch_pred = model(batch_input, MODULE_RECIPES['WBMISO'])  # batch_input.shape (batch_size K,M,S, 2)
                batch_pred = normalize_total_constraint(batch_pred, Pt)  # output (batch_size, M,K,N, 2)
                batch_pred = batch_pred.transpose(-2,-3)
                loss_list.append(SE_MAX_WBMISO(batch_input, batch_pred, sigma2) * 1 / WBMISO_R)

            if 'MCPA' in SeenTasks:
                batch_input = get_batch(PA_H_train, batch_id)
                batch_pred = model(batch_input.transpose(1,2), MODULE_RECIPES['MCPA'])
                batch_pred = normalize_MCPA(batch_pred, Pt=Pt)
                loss_list.append (SE_MAX_MCPA(batch_input, batch_pred, sigma2=sigma2) * 1/PA_R)

            if 'D2DPC' in SeenTasks:
                batch_input = get_batch(PC_H_train, batch_id)
                batch_pred = model(batch_input, MODULE_RECIPES['D2DPC'])  # batch_input.shape (batch_size K,M,S, 2)
                batch_pred = normalize_power_allocation(batch_pred, Pt)
                loss_list.append(SE_MAX_PC(batch_input, batch_pred, sigma2) * 1 / PA_R)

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
                pred = model(MIMO_H_test, MODULE_RECIPES['MIMO'])
                pred = pred.permute(0, 3, 1, 2, 4)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MIMO(MIMO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                print('Data rate in MU-MIMO system, test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / MIMO_R_test.mean()) * 100))
                loss_list_MIMO.append(dr_test.cpu().numpy())

                pred = model(MISO_H_test, MODULE_RECIPES['MISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_MISO(MISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()


                print('Data rate in MU-MISO system, test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / MISO_R_test.mean()) * 100))
                loss_list_MISO.append(dr_test.cpu().numpy())


                pred = model(MISO_H_test, MODULE_RECIPES['MISO_ModelDriven'])
                v_pred = MISO_MODEL_BASED(pred.transpose(-2,-3),MISO_H_test)
                v_pred = normalize_total_constraint(v_pred, Pt)
                neg_rate = SE_MAX_MISO(MISO_H_test, v_pred, sigma2)
                dr_test = -neg_rate.detach()


                print('Data rate in MU-MISO system (model_driven) , test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / MISO_R_test.mean()) * 100))
                loss_list_MISO_model_driven.append(dr_test.cpu().numpy())

                pred = model(CB_H_test.transpose(1,2), MODULE_RECIPES['CB'])
                pred = normalize_perBS_constraint(pred, Pt)
                neg_rate = SE_MAX_CB(CB_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()


                print('Data rate in CB system, test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / CB_R_test.mean()) * 100))
                loss_list_CB.append(dr_test.cpu().numpy())

                pred = model(WBMISO_H_test, MODULE_RECIPES['WBMISO'])
                pred = pred.transpose(-2, -3)
                pred = normalize_total_constraint(pred, Pt)
                neg_rate = SE_MAX_WBMISO(WBMISO_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()


                print('Data rate in WB-MISO system, test set: {}[{:.2f}%]'.format(
                    dr_test, float(dr_test.cpu() / WBMISO_R_test.mean()) * 100))
                loss_list_WBMISO.append(dr_test.cpu().numpy())


                pred = model(PA_H_test.transpose(1,2),  MODULE_RECIPES['MCPA'])  # batch_input.shape (batch_size K,M,S, 2)
                pred = normalize_MCPA(pred, Pt=Pt)
                neg_rate = SE_MAX_MCPA(PA_H_test, pred, sigma2=sigma2)
                dr_test = -neg_rate.detach()

                print('Data rate in MCPA system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / PA_R_test.mean()) * 100))
                loss_list_MCPA.append(dr_test.cpu().numpy())


                pred = model(PC_H_test, MODULE_RECIPES['D2DPC'])  # batch_input.shape (batch_size K,M,S, 2)
                pred = normalize_power_allocation(pred, Pt)
                neg_rate = SE_MAX_PC(PC_H_test, pred, sigma2)
                dr_test = -neg_rate.detach()

                print('Data rate in D2DPC system, test set: {}[{:.2f}%]'.format(
                    dr_test,float(dr_test.cpu() / PC_R_test.mean()) * 100))
                loss_list_D2DPC.append(dr_test.cpu().numpy())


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
    "NR":S,
    'Pt': Pt,
    'sigma2': sigma2,
    "ModelName": "PE-MoFormer",
    'NumEpoch': num_epoch,
    'HiddenDim': hidden_dim,
    'LearningRate': learning_rate,
    'TrainingSize': train_size,
    'BatchSize': batch_size,
}

loss_path = f'info/info_{timestamp}/' + 'loss_unsupervised_' + '_'.join(
    [str(i) for i in hidden_dim]) \
            + '_Ntrain' + str(train_size) + f'SNR{SNR}dBTx{N}Nr{K}S{S}.mat'

sio.savemat(loss_path, {
    #'CHEST': loss_list_CHEST,
    #'SIGDET': loss_list_SIGDET,
    'MIMO': loss_list_MIMO,
    'MIMO_perfect': MIMO_R_test.mean(),
    'MISO': loss_list_MISO,
    'MISO_perfect': MISO_R_test.mean(),
    'MISO_model_driven': loss_list_MISO,
    'CB': loss_list_CB,
    'CB_perfect':CB_R_test.mean(),
    'WBMISO': loss_list_WBMISO,
    'WBMISO_perfect': WBMISO_R_test.mean(),
    'MCPA':loss_list_MCPA,
    'MCPA_perfect': PA_R_test.mean(),
    'D2DPC': loss_list_D2DPC,
    'D2DPC_perfect':PC_R_test.mean(),
})

with open(f'info/info_{timestamp}/info_dict.json', 'w', encoding='utf-8') as f:
    json.dump(info_dict, f, indent=2)
