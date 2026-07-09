
clc;clear;
K = 1; % 基站个数
T = 16; % 发射天线个数
R = 2; % 接收天线个数
epsilon = 1e-4; % 收敛条件
sigma2 = 1; % 噪声功率
snr = 10; % 信噪比
P = db2pow(snr)*sigma2; % 发射功率
 
I = 3; % 每个基站服务的用户个数
alpha1 = ones(I,K); % 权重系数，都假设相同
 
d = R; % 假设每个用户有R路独立的数据流
 
max_iter = 100;
mount =2000;
H_set = cell(mount,1);

V_set = cell(mount,1);
H_mat = zeros(mount,I,R,T);
V_mat = zeros(mount,I,T,R);
rate_mat = zeros(mount,1);
test_set_path = './data/';
user0_list_wmmse = zeros(mount,1);
is_train = false;
SV = true;
if SV
load('data\test_set_MIMOSV2000_SNR10dBNt16Nr3S2.mat')
end
for i_mount = 1:mount
    disp(i_mount)

    H = cell(I,K,K); % 信道系数
    for i=1:I
        for k = 1:K
            for j=1:K
               if SV
                   H{i,k,j}=reshape(H_mat(i_mount,i,:,:),[R,T]);
               else
                    H{i,k,j}=sqrt(1/2)*(randn(R,T)+1i*randn(R,T));
               end
%                H{i,k,j}=reshape(H_mat(i_mount,i,:,:),[R,T]);
            end
        end
    end
    if ~is_train
        rate = []; % 初始化一个空向量记录rate

        U = cell(I,K);
        U(:)={zeros(R,d)};

        % 随机初始化发射波束向量
        V = cell(I,K); % 算法第一行
        for i=1:I
            for k=1:K
                v = randn(T,d)+1i*randn(T,d); % 随机初始化
                V{i,k}=sqrt(P/I)*v/norm(v,'fro');
            end
        end 

        % 求初始化发射波束V后求系统和速率
        [rate_old,rate_list] = sum_rate(H,V,sigma2,R,I,K,alpha1);
        rate = [rate rate_old];

        iter1 = 1;
        while(1)
            U = find_U(H,V,sigma2,R,I,K,d); % Tbale I line 4 in p.4435
            W = find_W(U,H,V,I,K,d); % Tbale I line 5 in p.4435
            V = find_V(alpha1,H,U,W,T,I,K,P); % Tbale I line 6 in p.4435
            [rate_new,rate_list] = sum_rate(H,V,sigma2,R,I,K,alpha1);
            rate = [rate rate_new];
            iter1 = iter1 + 1;
            if abs(rate_new-rate_old) / rate_old < epsilon || iter1 > max_iter
                break;
            end
            rate_old = rate_new;
        end
        user0_list_wmmse (i_mount) = real(rate_list(1));
        H_concat = zeros(I,R,T);
        V_concat = zeros(I,T,R);
        for i = 1:I
            H_concat(i,:,:) = H{i};
            V_concat(i,:,:) = V{i};
        end

        H_mat(i_mount,:,:,:) = H_concat;
        V_mat(i_mount,:,:,:) = V_concat;
        rate_mat(i_mount) = rate_new;
    else
        H_concat = zeros(I,R,T);
        for i = 1:I
            H_concat(i,:,:) = H{i};
        end
        H_mat(i_mount,:,:,:) = H_concat;
    end
        
end

if SV
    SV_STR = 'SV';
else
    SV_STR = '';
end
if is_train 
    save([test_set_path, 'train_set_MIMO',SV_STR, num2str(mount), '_SNR', num2str(snr),'dBNt',num2str(T),'Nr',num2str(I),'S',num2str(R), '.mat'], 'H_mat');
else
    save([test_set_path, 'test_set_MIMO',SV_STR, num2str(mount), '_SNR', num2str(snr),'dBNt',num2str(T),'Nr',num2str(I),'S',num2str(R), '.mat'], 'H_mat', 'V_mat', 'rate_mat');
end

% plot(0:iter1-1,rate,'r-o')
% grid on
% xlabel('Iterations')
% ylabel('Sum rate (bits per channel use)')
% set(gca,'GridLineStyle',':','GridColor','k','GridAlpha',1)
% title('MIMO-IFC, K=4, T=3, R=2, \epsilon=1e-3','Interpreter','tex')
% %title('SISO-IFC, K=3, T=1, R=1, \epsilon=1e-3','Interpreter','tex')
% 
% disp(rate_new)

function U = find_U(H,V,sigma2,R,I,K,d)
    J = cell(I,K);
    J(:)={zeros(R,R)};
    U = cell(I,K);
    U(:)={zeros(R,d)};
    for i=1:I
        for k=1:K
            for j=1:K
                for l=1:I
                    J{i,k} = J{i,k} + H{i,k,j}*V{l,j}*(V{l,j}')*(H{i,k,j}'); % 算法Table I, 第四行括号求和的部分
                end
            end
            J{i,k} = J{i,k} + sigma2*eye(R); % 算法Table I, 第四行括号求和加上噪声项的部分
            U{i,k} = J{i,k}\H{i,k,k}*V{i,k}; % 算法Table I, 第四行括号求逆，然后乘以H乘以V
        end
    end     
end

function W = find_W(U,H,V,I,K,d)
    W = cell(I,K);
    W(:) = {zeros(d,d)};
    for i=1:I
        for k=1:K
            W{i,k} = inv(eye(d)-U{i,k}'*H{i,k,k}*V{i,k}); % 算法Table I, 第五行
        end
    end
end

function V = find_V(alpha1,H,U,W,T,I,K,P)
    V = cell(I,K);
    A = cell(K);
    A(:) = {zeros(T,T)};
    
 
    for k=1:K   % 公式15括号内求和部分     
        for j=1:K
            for l=1:I
                A{k} = A{k} + alpha1(l,j)*H{l,j,k}'*U{l,j}*W{l,j}*(U{l,j}')*H{l,j,k};
            end
        end   
    end 
    
    max_iter = 100; % 二分法查找最优对偶变量\mu
    mu = zeros(K,1);
    for k=1:K % 对每个基站迭代寻找最优\mu
        mu_min = 0;
        mu_max = 10;
        iter = 0;
        while(1)
            mu1 = (mu_max+mu_min) / 2;
            P_tem = 0;
            for i=1:I % 计算功率和
                V_tem = inv((A{k}+mu1*eye(T)))*alpha1(i,k)*((H{i,k,k}')*U{i,k}*W{i,k}); % 公式15
                P_tem = P_tem + real(trace(V_tem*V_tem'));
            end
            if P_tem > P
                mu_min = mu1;
            else
                mu_max = mu1;
            end
            iter = iter + 1;
 
            if abs(mu_max - mu_min) < 1e-5 || iter > max_iter
                break
            end
        end
        mu(k) = mu1;
    end
 
    for i=1:I
        for k=1:K
            V{i,k} =  inv((A{k}+mu(k)*eye(T)))*alpha1(i,k)*((H{i,k,k}')*U{i,k}*W{i,k}); % 公式15
        end 
    end 
end

function [system_rate,rate] = sum_rate(H,V,sigma2,R,I,K,alpha1)
    rate = zeros(I,K);
    for i=1:I
        for k = 1:K
            temp = zeros(R,R);
            for l=1:I
                for j=1:K
                    if l~=i || j~=k
                        temp = temp + H{i,k,j}*V{l,j}*(V{l,j}')*(H{i,k,j}');
                    end
                end
            end
            rate(i,k) = log2(det(eye(R)+H{i,k,k}*V{i,k}*(V{i,k}')*(H{i,k,k}')*inv(temp + sigma2*eye(R)))); % 公式2
        end
    end
    system_rate = real(sum(sum(rate.*alpha1)));
end