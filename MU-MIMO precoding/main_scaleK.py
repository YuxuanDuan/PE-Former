import torch.optim as optim
from EdgeHetGNN import SumEdgeHetGNN
from PE_Former_MU_MIMO import PE_Former_MU_MIMO
from Transformer_2D import Transformer_2D
from utils import *
from data_process import *
import argparse
from HierFormer_new import HierFormer

parser = argparse.ArgumentParser()
parser.add_argument('-n','--name', type=str, default=None)
args = parser.parse_args()

# parameters of environment
K_min = 4
K_max = 10
K_min_seen = 6
K_max_seen = 8


M = 64
S = 4
L = 15 # nums of paths
beta = [1] * K_max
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
test_size = 1000

batch_size = 100
num_epoch = 50
model_name = 'VanillaTransformer'
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

###################################### load data ########################################
if channel_model == 'SV':
    data_path = f'data set/Train_SV{10000}_K_scale_F{K_min_seen}T{K_max_seen}_Nt{M}S{S}.mat'
    test_path = f'data set/Test_Labeled_SV{test_size}_K_scale_F{K_min}T{K_max}_Nt{M}S{S}.mat'
else:
    raise NotImplementedError
dr_train_list = []
dr_test_list = []
data_set = sio.loadmat(data_path)
H_train_set,train_mask = data_set['H_mat'][:train_size], data_set['mask'][:train_size]

train_set = torch.stack([torch.FloatTensor(np.real(H_train_set)),torch.FloatTensor(np.imag(H_train_set))],dim=-1)
train_mask = torch.FloatTensor(train_mask)

data = sio.loadmat(test_path)
H_test_set, R_test_set, test_mask = data['H_mat'], data['average_rate'],data['mask']
test_set =  torch.stack([torch.FloatTensor(np.real(H_test_set)),torch.FloatTensor(np.imag(H_test_set))],dim=-1)
test_mask = torch.FloatTensor(test_mask)

print(f'wmmse rate {R_test_set.mean()}')


train_set = train_set.to(device)
test_set = test_set.to(device)
train_mask = train_mask.to(device)
test_mask = test_mask.to(device)

################################## load model ############################################
if model_name in {'EdgeGCN'}:
    input_dim = 2
    hidden_dim =[64,64,64,64]
    output_dim = 2
    if model_name == 'EdgeGCN':
        model = SumEdgeHetGNN(M, K_max, S, input_dim, hidden_dim, output_dim, device)
elif model_name == 'PE-Former':
    input_dim = 2
    hidden_dim = [32,32,32]
    output_dim = 2
    model = PE_Former_MU_MIMO([input_dim]+hidden_dim+[output_dim],1)
elif model_name == 'Transformer_2D':
    input_dim = 2
    hidden_dim = [32,32,32]
    output_dim = 2
    model = Transformer_2D([input_dim]+hidden_dim+[output_dim],dk_ratio=1.0)
elif model_name == 'HPE-Former':
    input_dim = 2
    hidden_dim = [16,16,16]
    output_dim = 2
    model = HierFormer([input_dim]+hidden_dim+[output_dim],M)
else:
    raise NotImplementedError
model.to(device)

if model_name == 'HierFormer':
    learning_rate = 5e-4
else:
    learning_rate = 2e-3
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)

# load_model = False
# load_learning_rate_from_saved_model = False
# model_path = 'saved parameters/' + str(model_name) + '_' + '-'.join(
#     [str(i) for i in hidden_dim]) + '_n' + str(train_size) + f'SNR{SNR}dBTx{M}Nr{K}S{S}channel{channel_model}'
# # 是否预加载模型
# if load_model:
#     checkpoint = torch.load(model_path)
#     model.load_state_dict(checkpoint['net'])
#     optimizer.load_state_dict(checkpoint['optimizer'])
#     if not load_learning_rate_from_saved_model:
#         for param_group in optimizer.param_groups:
#             param_group['lr'] = learning_rate   # 如果不加载学习率，就将优化器中的学习率设置为上面设定的learning rate

for i_epoch in range(num_epoch):
    model.train()
    batch_id_iter, num_iter = get_batch_iter(train_size, batch_size)
    loss_list = list()

    for batch_id in batch_id_iter:
        batch_input = get_batch(train_set, batch_id)
        batch_mask = get_batch(train_mask,batch_id)
        batch_pred = model(batch_input,batch_mask) # batch_input.shape (batch_size K,M,S, 2)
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
            pred = model(test_set,test_mask)
            pred = normalize_precoder(pred, Pt, allocation)
            neg_rate = unsupervised_criterion_mimo(test_set, pred,sigma2,device)
            dr_test = -neg_rate.detach()

            pred = model(train_set[0: test_set.shape[0], :],train_mask[0: test_set.shape[0], :])
            pred = normalize_precoder(pred, Pt, allocation)
            neg_rate = unsupervised_criterion_mimo(train_set[0: test_set.shape[0], :], pred,sigma2, device)
            dr_train = -neg_rate.detach()

        print('negative data rate of pre-coder matrix, test set: {}, training set: {}'.format(
            dr_test, dr_train))
        dr_test_list.append(dr_test.cpu().numpy())
        dr_train_list.append(dr_train.cpu().numpy())

        print('current learning rate: {}'.format(optimizer.param_groups[0]['lr']))
        print('*' * 40)

print('*'*40)
print('泛化性测试')
with open('info/gen.txt','w') as f:
    with torch.no_grad():
        model.eval()
        NUE = test_mask.sum(1)[:, 0, 0].to(torch.int)
        for k in range(K_min,K_max+1):
            idx = (NUE == k)
            pred = model(test_set[idx],test_mask[idx])
            pred = normalize_precoder(pred, Pt, allocation)
            neg_rate = unsupervised_criterion_mimo(test_set[idx], pred, sigma2, device)
            dr_test = -neg_rate.detach()
            print(f'K {k} {dr_test.to("cpu").numpy() / float(R_test_set[k-K_min][0]) * 100:.2f}')
            f.write(f'{dr_test.to("cpu").numpy() / float(R_test_set[k-K_min][0]) * 100:.2f}\n')


