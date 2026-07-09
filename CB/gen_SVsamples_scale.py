import numpy as np
from scipy.io import savemat


def spreadAoD(mu, std): #laplacian distribution
    b=std/np.sqrt(2)
    a=np.random.rand()-0.5 #probability related to CDF
    x=mu-b*np.sign(a)*np.log(1-2*abs(a)) #value corresponding to probability a
    return x

def generate_multi_cell_MISO_SV(num,M,K,Nt,Ncl=4,Nray=5,d_lamda=0.5,beta=1,std=10/180*np.pi):
    Ct = np.arange(Nt).reshape(1,Nt)
    # Cr = np.arange(Nr).reshape(Nr,1)
    H = np.zeros([num,M,M*K,Nt],dtype=complex)
    for i_num in range(num):
        if i_num%10==0:
            print(f'generating {i_num}')
        for m in range(M):
            for mk in range(M*K):
                Htemp = np.zeros([Nt],dtype=complex)
                for ii in range(Ncl):
                    fhi_i = np.random.uniform(0,2*np.pi)
                    # the_i = np.random.uniform(0,2*np.pi)
                    for jj in range(Nray):
                        a = (np.random.randn()+1j*np.random.randn())/np.sqrt(2)
                        fhi_ij = spreadAoD(fhi_i,std)
                        ft_Nt = 1 / np.sqrt(Nt) * np.exp(Ct * 1j * 2 * np.pi * d_lamda * np.sin(fhi_ij))
                        # b = (np.random.randn()+1j*np.random.randn())/np.sqrt(2)
                        # the_ij = spreadAoD(the_i,std)
                        # ft_Nr = 1 / np.sqrt(Nr) * np.exp(Cr * 1j * 2 * np.pi * d_lamda * np.sin(the_ij))
                        # plusterm = np.matmul(b*ft_Nr,a*ft_Nt)
                        plusterm = a * ft_Nt
                        Htemp = Htemp+ plusterm
                H[i_num,m,mk,:] = Htemp
        H[i_num] = H[i_num] * np.sqrt(Nt/Ncl/Nray)
    H = H.reshape([num,M,M,K,Nt])
    return H



def generate_multi_cell_channel(num,M,K,N,type='Ray'):
    if type == 'Ray':
        H = 1/np.sqrt(2) * (np.random.randn(num,M,M,K,N) + 1j * np.random.randn(num,M,M,K,N))
    elif type == 'SV':
        H = generate_multi_cell_MISO_SV(num,M,K,N)
    else:
        raise NameError('Unknown type')
    Alpha = np.random.uniform(low=np.sqrt(0.5),high=1,size=(num,M,M,K,N))
    for m in range(M):
        Alpha[:,m,m,:,:] = 1
    H = H * Alpha
    return H





def generate_multi_cell_channel_K_scale(num,min_K,max_K,min_K_seen,max_K_seen,M,N,is_Train=True,channel_model='SV'):
    H = np.zeros([num,M,M,max_K,N],dtype=complex)
    mask = np.zeros([num,M,M,max_K,N],dtype=int)
    mean_K = (min_K + max_K)//2

    if is_Train:
        samples = np.floor(np.random.exponential(mean_K,num))
        samples = np.clip(samples,min_K_seen,max_K_seen)

    else:
        samples = np.floor(np.random.uniform(min_K,max_K+1,num))
        samples = np.clip(samples,min_K,max_K)

    counts = np.bincount(samples.astype(int))
    pre = 0
    count_list = []
    for k,count in enumerate(counts):
        if count== 0:
            continue
        print(k,count)
        count_list.append(count)
        print(f'Generate samples where K = {k}')
        h_temp = generate_multi_cell_channel(count,M,k,N,channel_model)
        print(f'Done.')
        H[pre:pre + count,:,:,:k,:] = h_temp
        mask[pre:pre+count,:,:,:k,:] = 1
        pre = pre + count

    if is_Train:
        shuffle_idx = np.random.permutation(H.shape[0])
        H = H[shuffle_idx]
        mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)


def generate_multi_cell_channel_N_scale(num,min_N,max_N,min_N_seen,max_N_seen,M,K,is_Train=True,channel_model='SV'):
    H = np.zeros([num,M,M,K,max_N],dtype=complex)
    mask = np.zeros([num,M,M,K,max_N],dtype=int)
    count_list = []
    pre = 0
    if is_Train:
        n = min_N_seen
        count = int(num / (1+np.log2(max_N_seen / min_N_seen)))
        while n<= max_N_seen:
            h_temp = generate_multi_cell_channel(count,M,K,n,channel_model)
            H[pre:pre + count, :,:, :, :n] = h_temp
            mask[pre:pre + count, :,:, :, :n] = 1
            pre = pre + count
            print(n, count)
            count_list.append(count)
            n = n*2

        shuffle_idx = np.random.permutation(H.shape[0])
        H = H[shuffle_idx]
        mask = mask[shuffle_idx]

    else:
        n = min_N
        count = int(num / (1+np.log2(max_N / min_N)))
        while n<= max_N:
            h_temp = generate_multi_cell_channel(count,M,K,n,channel_model)
            H[pre:pre + count,:,:,:,:n] = h_temp
            mask[pre:pre+count,:,:,:,:n] = 1
            pre = pre + count
            print(n, count)
            count_list.append(count)
            n = n*2
    return H,mask,np.array(count_list,dtype=int)


    # if is_Train:
    #     samples = np.floor(np.random.uniform(min_N_seen,max_N_seen+1,num))
    #     samples = np.clip(samples,min_N_seen,max_N_seen)
    #
    # else:
    #     samples = np.floor(np.random.uniform(min_N,max_N+1,num))
    #     samples = np.clip(samples,min_N,max_N)
    #
    # counts = np.bincount(samples.astype(int))
    # pre = 0
    # count_list = []
    # for n,count in enumerate(counts):
    #     if count== 0:
    #         continue
    #     print(n,count)
    #     count_list.append(count)
    #     print(f'Generate samples where N = {n}')
    #     h_temp = generate_multi_cell_channel(count,M,K,n,channel_model)
    #     print(f'Done.')
    #     H[pre:pre + count,:,:,:,:n] = h_temp
    #     mask[pre:pre+count,:,:,:,:n] = 1
    #     pre = pre + count
    #
    # if is_Train:
    #     shuffle_idx = np.random.permutation(H.shape[0])
    #     H = H[shuffle_idx]
    #     mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)


def generate_multi_cell_channel_M_scale(num,min_M,max_M,min_M_seen,max_M_seen,K,N,is_Train=True,channel_model='SV'):
    H = np.zeros([num,max_M,max_M,K,N],dtype=complex)
    mask = np.zeros([num,max_M,max_M,K,N],dtype=int)


    if is_Train:
        samples = np.floor(np.random.uniform(min_M_seen,max_M_seen+1,num))
        samples = np.clip(samples,min_M_seen,max_M_seen)

    else:
        samples = np.floor(np.random.uniform(min_M,max_M+1,num))
        samples = np.clip(samples,min_M,max_M)

    counts = np.bincount(samples.astype(int))
    pre = 0
    count_list = []
    for m,count in enumerate(counts):
        if count== 0:
            continue
        print(m,count)
        count_list.append(count)
        print(f'Generate samples where M = {m}')
        h_temp = generate_multi_cell_channel(count,m,K,N,channel_model)
        print(f'Done.')
        H[pre:pre + count,:m,:m,:,:] = h_temp
        mask[pre:pre+count,:m,:m,:,:] = 1
        pre = pre + count

    if is_Train:
        shuffle_idx = np.random.permutation(H.shape[0])
        H = H[shuffle_idx]
        mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)

if __name__ == '__main__':

    # For gen == N, K should be set = 4!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    K = 4
    M = 3
    N = 64
    num =3999
    channel_model = 'SV'

    is_Train = True
    gen = 'N' # 'N' 'K' or 'M' or ‘no_scale’

    # H 输出 bs,K,S,Nt
    if gen == 'K':
        K_min = 4
        K_max = 10
        K_min_seen = 6
        K_max_seen = 8
        H, mask,countList = generate_multi_cell_channel_K_scale(num,K_min,K_max,K_min_seen,K_max_seen,M,N,is_Train,channel_model)
        # print(H,mask)
        # h = generate_HMIMO_SV(training_num,K,M,S)
        # print(h.shape)
        if is_Train:
            file_name = f'data/Train_SV_CB{num}_K_scale_F{K_min_seen}T{K_max_seen}_Nt{N}M{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data/Test_SV_CB{num}_K_scale_F{K_min}T{K_max}_Nt{N}M{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})

    if gen == 'N':
        N_min = 2**4
        N_max = 2**8
        N_min_seen = 2**5
        N_max_seen = 2**7


        H, mask,countList = generate_multi_cell_channel_N_scale(num,N_min,N_max,N_min_seen,N_max_seen,M,K,is_Train,channel_model)
        # print(H,mask)
        # h = generate_HMIMO_SV(training_num,K,M,S)
        # print(h.shape)
        if is_Train:
            file_name = f'data/Train_SV_CB{num}_N_scale_F{N_min_seen}T{N_max_seen}_K{K}M{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data/Test_SV_CB{num}_N_scale_F{N_min}T{N_max}_K{K}M{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})


    if gen == 'M':
        M_min = 2
        M_max = 6
        M_min_seen = 3
        M_max_seen = 5
        H, mask,countList = generate_multi_cell_channel_M_scale(num,M_min,M_max,M_min_seen,M_max_seen,K,N,is_Train,channel_model)

        # print(h.shape)
        if is_Train:
            file_name = f'data/Train_SV_CB{num}_M_scale_F{M_min_seen}T{M_max_seen}_K{K}Nt{N}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data/Test_SV_CB{num}_M_scale_F{M_min}T{M_max}_K{K}Nt{N}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})

    if gen == 'no_scale':
        H = generate_multi_cell_channel(num,M,K,N,type=channel_model)
        if is_Train:
            file_name = f'data/train_set_SV_CB{num}_Nt{N}K{K}M{M}.mat'
            savemat(file_name, {"H_mat": H})
        else:
            file_name = f'data/test_set_SV_CB{num}_Nt{N}K{K}M{M}.mat'
            savemat(file_name, {"H_mat": H})


