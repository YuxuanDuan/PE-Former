import numpy as np
from scipy.io import savemat
def spreadAoD(mu, std): #laplacian distribution
    b=std/np.sqrt(2)
    a=np.random.rand()-0.5 #probability related to CDF
    x=mu-b*np.sign(a)*np.log(1-2*abs(a)) #value corresponding to probability a
    return x

def generate_HMIMO_SV(num,K,Nt,Nr,Ncl=4,Nray=5,d_lamda=0.5,beta=1,std=10/180*np.pi):
    Ct = np.arange(Nt).reshape(1,Nt)
    Cr = np.arange(Nr).reshape(Nr,1)
    H = np.zeros([num,K*Nr,Nt],dtype=complex)
    for i_num in range(num):
        for k in range(K):
            Htemp = np.zeros([Nr,Nt],dtype=complex)
            for ii in range(Ncl):
                fhi_i = np.random.uniform(0,2*np.pi)
                the_i = np.random.uniform(0,2*np.pi)
                for jj in range(Nray):
                    a = (np.random.randn()+1j*np.random.randn())/np.sqrt(2)
                    fhi_ij = spreadAoD(fhi_i,std)
                    ft_Nt = 1 / np.sqrt(Nt) * np.exp(Ct * 1j * 2 * np.pi * d_lamda * np.sin(fhi_ij))
                    b = (np.random.randn()+1j*np.random.randn())/np.sqrt(2)
                    the_ij = spreadAoD(the_i,std)
                    ft_Nr = 1 / np.sqrt(Nr) * np.exp(Cr * 1j * 2 * np.pi * d_lamda * np.sin(the_ij))
                    plusterm = np.matmul(b*ft_Nr,a*ft_Nt)
                    Htemp = Htemp+ plusterm
            H[i_num,k*Nr:(k+1)*Nr,:] = Htemp
        H[i_num] = H[i_num] * np.sqrt(Nt*Nr/Ncl/Nray)
    H = H.reshape([num,K,Nr,Nt])

    return H


def generate_HMIMO_SV_K_scale(num,min_K,max_K,min_K_seen,max_K_seen,Nt,Nr,is_Train=True):
    H = np.zeros([num,max_K,Nr,Nt],dtype=complex)
    mask = np.zeros([num,max_K,Nr,Nt],dtype=int)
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
        h_temp = generate_HMIMO_SV(count,k,Nt,Nr)
        print(f'Done.')
        H[pre:pre + count,:k,:,:] = h_temp
        mask[pre:pre+count,:k,:,:] = 1
        pre = pre + count

    if is_Train:
        shuffle_idx = np.random.permutation(H.shape[0])
        H = H[shuffle_idx]
        mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)


def generate_HMIMO_SV_N_scale(num,K,min_N,max_N,min_N_seen,max_N_seen,Nr,is_Train=True):
    H = np.zeros([num,K,Nr,max_N],dtype=complex)
    mask = np.zeros([num,K,Nr,max_N],dtype=int)
    pre = 0
    count_list = []


    if is_Train:
        n = min_N_seen
        count = int(num / (1+np.log2(max_N_seen / min_N_seen)))
        while n<= max_N_seen:
            h_temp = generate_HMIMO_SV(count, K, n, Nr)
            H[pre:pre + count, :, :, :n] = h_temp
            mask[pre:pre + count, :, :, :n] = 1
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
            h_temp = generate_HMIMO_SV(count, K, n, Nr)
            H[pre:pre + count, :, :, :n] = h_temp
            mask[pre:pre + count, :, :, :n] = 1
            pre = pre + count
            print(n, count)
            count_list.append(count)
            n = n*2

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
    #     h_temp = generate_HMIMO_SV(count,K,n,Nr)
    #     print(f'Done.')
    #     H[pre:pre + count,:,:,:n] = h_temp
    #     mask[pre:pre+count,:,:,:n] = 1
    #     pre = pre + count
    #
    # if is_Train:
    #     shuffle_idx = np.random.permutation(H.shape[0])
    #     H = H[shuffle_idx]
    #     mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)


def generate_HMIMO_SV_S_scale(num,K,Nt,min_S,max_S,min_S_seen,max_S_seen,is_Train=True):
    H = np.zeros([num,K,max_S,Nt],dtype=complex)
    mask = np.zeros([num,K,max_S,Nt],dtype=int)


    if is_Train:
        samples = np.floor(np.random.uniform(min_S_seen,max_S_seen+1,num))
        samples = np.clip(samples,min_S_seen,max_S_seen)

    else:
        samples = np.floor(np.random.uniform(min_S,max_S+1,num))
        samples = np.clip(samples,min_S,max_S)

    counts = np.bincount(samples.astype(int))
    pre = 0
    count_list = []
    for s,count in enumerate(counts):
        if count== 0:
            continue
        print(s,count)
        count_list.append(count)
        print(f'Generate samples where S = {s}')
        h_temp = generate_HMIMO_SV(count,K,Nt,s)
        print(f'Done.')
        H[pre:pre + count,:,:s,:] = h_temp
        mask[pre:pre+count,:,:s,:] = 1
        pre = pre + count

    if is_Train:
        shuffle_idx = np.random.permutation(H.shape[0])
        H = H[shuffle_idx]
        mask = mask[shuffle_idx]

    return H,mask,np.array(count_list,dtype=int)

if __name__ == '__main__':
    K = 20
    M = 128
    S = 4
    num = 10000
    is_Train = False
    gen = 'no_scale' # 'N' 'S' or 'K'
    # H 输出 bs,K,S,Nt
    if gen == 'K':
        K_min = 4
        K_max = 10
        K_min_seen = 6
        K_max_seen = 8
        H, mask,countList = generate_HMIMO_SV_K_scale(num,K_min,K_max,K_min_seen,K_max_seen,M,S,is_Train)
        # print(H,mask)
        # h = generate_HMIMO_SV(training_num,K,M,S)
        # print(h.shape)
        if is_Train:
            file_name = f'data set/Train_SV{num}_K_scale_F{K_min_seen}T{K_max_seen}_Nt{M}S{S}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data set/Test_SV{num}_K_scale_F{K_min}T{K_max}_Nt{M}S{S}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})

    if gen == 'N':
        N_min = 2**4
        N_max = 2**8
        N_min_seen = 2**6
        N_max_seen = 2**7
        H, mask,countList = generate_HMIMO_SV_N_scale(num,K,N_min,N_max,N_min_seen,N_max_seen,S,is_Train)
        # print(H,mask)
        # h = generate_HMIMO_SV(training_num,K,M,S)
        # print(h.shape)
        if is_Train:
            file_name = f'data set/Train_SV{num}_N_scale_F{N_min_seen}T{N_max_seen}_K{K}S{S}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data set/Test_SV{num}_N_scale_F{N_min}T{N_max}_K{K}S{S}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})


    if gen == 'S':
        S_min = 1
        S_max = 6
        S_min_seen = 3
        S_max_seen = 4
        H, mask,countList = generate_HMIMO_SV_S_scale(num,K,M,S_min,S_max,S_min_seen,S_max_seen,is_Train)
        # print(H,mask)
        # h = generate_HMIMO_SV(training_num,K,M,S)
        # print(h.shape)
        if is_Train:
            file_name = f'data set/Train_SV{num}_S_scale_F{S_min_seen}T{S_max_seen}_K{K}Nt{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask})
        else:
            file_name = f'data set/Test_SV{num}_S_scale_F{S_min}T{S_max}_K{K}Nt{M}.mat'
            savemat(file_name, {"H_mat": H, "mask": mask,"countList":countList})

    if gen == 'no_scale':
        H = generate_HMIMO_SV(num,K,M,S)
        if is_Train:
            file_name = f'data set/train_set_MIMOSV{num}_SNR{10}dBNt{M}Nr{K}S{S}.mat'
            savemat(file_name, {"H_mat": H})
        else:
            file_name = f'data set/test_set_MIMOSV{num}_SNR{10}dBNt{M}Nr{K}S{S}.mat'
            savemat(file_name, {"H_mat": H})


