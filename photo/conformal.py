import numpy as np
from scipy.special import softmax
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as tdata
import pandas as pd
import time
from tqdm import tqdm
from utils import validate, get_logits_targets, sort_sum
import pdb

# Conformalize a model with a calibration set.
# Save it to a file in .cache/modelname
# The only difference is that the forward method of ConformalModel also outputs a set.
class ConformalModel(nn.Module):
    def __init__(self, model, calib_loader, alpha, kreg=None, lamda=None, randomized=True, allow_zero_sets=False, pct_paramtune = 0.3, batch_size=32, lamda_criterion='size'):
        super(ConformalModel, self).__init__()
        self.model = model 
        self.alpha = alpha
        self.T = torch.Tensor([1.3]) #initialize (1.3 is usually a good value)
        self.T, calib_logits = platt(self, calib_loader)
        self.randomized=randomized
        self.allow_zero_sets=allow_zero_sets
        self.num_classes = len(calib_loader.dataset.dataset.classes)

        if kreg == None or lamda == None:
            kreg, lamda, calib_logits = pick_parameters(model, calib_logits, alpha, kreg, lamda, randomized, allow_zero_sets, pct_paramtune, batch_size, lamda_criterion)

        self.penalties = np.zeros((1, self.num_classes))
        self.penalties[:, kreg:] += lamda 

        calib_loader = tdata.DataLoader(calib_logits, batch_size = batch_size, shuffle=False, pin_memory=True)

        self.Qhat = conformal_calibration_logits(self, calib_loader)

    def forward(self, *args, randomized=None, allow_zero_sets=None, **kwargs):
        if randomized == None:
            randomized = self.randomized
        if allow_zero_sets == None:
            allow_zero_sets = self.allow_zero_sets
        logits = self.model(*args, **kwargs)
        
        with torch.no_grad():
            logits_numpy = logits.detach().cpu().numpy()
            scores = softmax(logits_numpy/self.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            S = gcq(scores, self.Qhat, I=I, ordered=ordered, cumsum=cumsum, penalties=self.penalties, randomized=randomized, allow_zero_sets=allow_zero_sets)

        return logits, S

# Computes the conformal calibration
def conformal_calibration(cmodel, calib_loader):
    print("Conformal calibration")
    with torch.no_grad():
        E = np.array([])
        for x, targets in tqdm(calib_loader):
            logits = cmodel.model(x.cuda()).detach().cpu().numpy()
            scores = softmax(logits/cmodel.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            E = np.concatenate((E,giq(scores,targets,I=I,ordered=ordered,cumsum=cumsum,penalties=cmodel.penalties,randomized=True, allow_zero_sets=True)))
            
        Qhat = np.quantile(E,1-cmodel.alpha,interpolation='higher')

        return Qhat 

# Temperature scaling
def platt(cmodel, calib_loader, max_iters=10, lr=0.01, epsilon=0.01):
    print("Begin Platt scaling.")
    # Save logits so don't need to double compute them
    logits_dataset = get_logits_targets(cmodel.model, calib_loader)
    logits_loader = torch.utils.data.DataLoader(logits_dataset, batch_size = calib_loader.batch_size, shuffle=False, pin_memory=True)

    T = platt_logits(cmodel, logits_loader, max_iters=max_iters, lr=lr, epsilon=epsilon)

    print(f"Optimal T={T.item()}")
    return T, logits_dataset 

"""


        INTERNAL FUNCTIONS


"""

### Precomputed-logit versions of the above functions.

class ConformalModelLogits(nn.Module):
    def __init__(self, model, calib_loader, alpha, kreg=None, lamda=None, randomized=True, allow_zero_sets=False, naive=False, LAC=False, pct_paramtune = 0.3, batch_size=32, lamda_criterion='size'):
        super(ConformalModelLogits, self).__init__()
        self.model = model 
        self.alpha = alpha
        self.randomized = randomized
        self.LAC = LAC
        self.allow_zero_sets = allow_zero_sets
        self.T = platt_logits(self, calib_loader)

        if (kreg == None or lamda == None) and not naive and not LAC:
            kreg, lamda, calib_logits = pick_parameters(model, calib_loader.dataset, alpha, kreg, lamda, randomized, allow_zero_sets, pct_paramtune, batch_size, lamda_criterion)
            calib_loader = tdata.DataLoader(calib_logits, batch_size=batch_size, shuffle=False, pin_memory=True)

        self.penalties = np.zeros((1, calib_loader.dataset[0][0].shape[0]))
        if not (kreg == None) and not naive and not LAC:
            self.penalties[:, kreg:] += lamda
        self.Qhat = 1-alpha
        if not naive and not LAC:
            self.Qhat = conformal_calibration_logits(self, calib_loader)
        elif not naive and LAC:
            gt_locs_cal = np.array([np.where(np.argsort(x[0]).flip(dims=(0,)) == x[1])[0][0] for x in calib_loader.dataset])
            scores_cal = 1-np.array([np.sort(torch.softmax(calib_loader.dataset[i][0]/self.T.item(), dim=0))[::-1][gt_locs_cal[i]] for i in range(len(calib_loader.dataset))]) 
            self.Qhat = np.quantile( scores_cal , np.ceil((scores_cal.shape[0]+1) * (1-alpha)) / scores_cal.shape[0] )

    def forward(self, logits, randomized=None, allow_zero_sets=None):
        if randomized == None:
            randomized = self.randomized
        if allow_zero_sets == None:
            allow_zero_sets = self.allow_zero_sets
        
        with torch.no_grad():
            logits_numpy = logits.detach().cpu().numpy()
            scores = softmax(logits_numpy/self.T.item(), axis=1)

            if not self.LAC:
                I, ordered, cumsum = sort_sum(scores)

                S = gcq(scores, self.Qhat, I=I, ordered=ordered, cumsum=cumsum, penalties=self.penalties, randomized=randomized, allow_zero_sets=allow_zero_sets)
            else:
                S = [ np.where( (1-scores[i,:]) < self.Qhat )[0] for i in range(scores.shape[0]) ]

        return logits, S

def conformal_calibration_logits(cmodel, calib_loader):
    with torch.no_grad():
        E = np.array([])
        for logits, targets in calib_loader:
            logits = logits.detach().cpu().numpy()

            scores = softmax(logits/cmodel.T.item(), axis=1)

            I, ordered, cumsum = sort_sum(scores)

            E = np.concatenate((E,giq(scores,targets,I=I,ordered=ordered,cumsum=cumsum,penalties=cmodel.penalties,randomized=True,allow_zero_sets=True)))
            
        Qhat = np.quantile(E,1-cmodel.alpha,interpolation='higher')

        return Qhat 

def platt_logits(cmodel, calib_loader, max_iters=10, lr=0.01, epsilon=0.01):
    nll_criterion = nn.CrossEntropyLoss().cuda()

    T = nn.Parameter(torch.Tensor([1.3]).cuda())

    optimizer = optim.SGD([T], lr=lr)
    for iter in range(max_iters):
        T_old = T.item()
        for x, targets in calib_loader:
            optimizer.zero_grad()
            x = x.cuda()
            x.requires_grad = True
            out = x/T
            loss = nll_criterion(out, targets.long().cuda())
            loss.backward()
            optimizer.step()
        if abs(T_old - T.item()) < epsilon:
            break
    return T 

### CORE CONFORMAL INFERENCE FUNCTIONS

# Generalized conditional quantile function.
def gcq(scores, tau, I, ordered, cumsum, penalties, randomized, allow_zero_sets):
    penalties_cumsum = np.cumsum(penalties, axis=1)
    sizes_base = ((cumsum + penalties_cumsum) <= tau).sum(axis=1) + 1  # 1 - 1001
    sizes_base = np.minimum(sizes_base, scores.shape[1]) # 1-1000

    if randomized:
        V = np.zeros(sizes_base.shape)
        for i in range(sizes_base.shape[0]):
            V[i] = 1/ordered[i,sizes_base[i]-1] * \
                    (tau-(cumsum[i,sizes_base[i]-1]-ordered[i,sizes_base[i]-1])-penalties_cumsum[0,sizes_base[i]-1]) # -1 since sizes_base \in {1,...,1000}.

        sizes = sizes_base - (np.random.random(V.shape) >= V).astype(int)
    else:
        sizes = sizes_base

    if tau == 1.0:
        sizes[:] = cumsum.shape[1] # always predict max size if alpha==0. (Avoids numerical error.)

    if not allow_zero_sets:
        sizes[sizes == 0] = 1 # allow the user the option to never have empty sets (will lead to incorrect coverage if 1-alpha < model's top-1 accuracy

    S = list()

    # Construct S from equation (5)
    for i in range(I.shape[0]):
        S = S + [I[i,0:sizes[i]],]

    return S

# Get the 'p-value'
def get_tau(score, target, I, ordered, cumsum, penalty, randomized, allow_zero_sets): # For one example
    idx = np.where(I==target)
    tau_nonrandom = cumsum[idx]

    if not randomized:
        return tau_nonrandom + penalty[0]
    
    U = np.random.random()

    if idx == (0,0):
        if not allow_zero_sets:
            return tau_nonrandom + penalty[0]
        else:
            return U * tau_nonrandom + penalty[0] 
    else:
        return U * ordered[idx] + cumsum[(idx[0],idx[1]-1)] + (penalty[0:(idx[1][0]+1)]).sum()

# Gets the histogram of Taus. 
def giq(scores, targets, I, ordered, cumsum, penalties, randomized, allow_zero_sets):
    """
        Generalized inverse quantile conformity score function.
        E from equation (7) in Romano, Sesia, Candes.  Find the minimum tau in [0, 1] such that the correct label enters.
    """
    E = -np.ones((scores.shape[0],))
    for i in range(scores.shape[0]):
        E[i] = get_tau(scores[i:i+1,:],targets[i].item(),I[i:i+1,:],ordered[i:i+1,:],cumsum[i:i+1,:],penalties[0,:],randomized=randomized, allow_zero_sets=allow_zero_sets)

    return E

### AUTOMATIC PARAMETER TUNING FUNCTIONS
def pick_kreg(paramtune_logits, alpha):
    gt_locs_kstar = np.array([np.where(np.argsort(x[0]).flip(dims=(0,)) == x[1])[0][0] for x in paramtune_logits])
    kstar = np.quantile(gt_locs_kstar, 1-alpha, interpolation='higher') + 1
    return kstar 

def pick_lamda_size(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets):
    # Calculate lamda_star
    lamda_star = 0.0
    best_size = iter(paramtune_loader).__next__()[0][1].shape[0]  # number of classes

    # Use the paramtune data to pick lamda. Does not violate exchangeability.
    for temp_lam in [0.001, 0.01, 0.1, 0.2, 0.5]:
        conformal_model = ConformalModelLogits(
            model,
            paramtune_loader,
            alpha=alpha,
            kreg=kreg,
            lamda=temp_lam,
            randomized=randomized,
            allow_zero_sets=allow_zero_sets,
            naive=False,
        )

        vals = validate(paramtune_loader, conformal_model, print_bool=False)
        sz_avg = vals[3]   # 第4个返回值仍然是 size

        if sz_avg < best_size:
            best_size = sz_avg
            lamda_star = temp_lam

    return lamda_star
    

def pick_lamda_adaptiveness(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets, strata=[[0,1],[2,3],[4,6],[7,10],[11,100],[101,1000]]):
    # Calculate lamda_star
    lamda_star = 0
    best_violation = 1
    # Use the paramtune data to pick lamda.  Does not violate exchangeability.
    for temp_lam in [0, 1e-5, 1e-4, 8e-4, 9e-4, 1e-3, 1.5e-3, 2e-3]: # predefined grid, change if more precision desired.
        conformal_model = ConformalModelLogits(model, paramtune_loader, alpha=alpha, kreg=kreg, lamda=temp_lam, randomized=randomized, allow_zero_sets=allow_zero_sets, naive=False)
        curr_violation = get_violation(conformal_model, paramtune_loader, strata, alpha)
        if curr_violation < best_violation:
            best_violation = curr_violation 
            lamda_star = temp_lam
    return lamda_star

def pick_parameters(model, calib_logits, alpha, kreg, lamda, randomized, allow_zero_sets, pct_paramtune, batch_size, lamda_criterion):
    num_paramtune = int(np.ceil(pct_paramtune * len(calib_logits)))
    paramtune_logits, calib_logits = tdata.random_split(calib_logits, [num_paramtune, len(calib_logits)-num_paramtune])
    calib_loader = tdata.DataLoader(calib_logits, batch_size=batch_size, shuffle=False, pin_memory=True)
    paramtune_loader = tdata.DataLoader(paramtune_logits, batch_size=batch_size, shuffle=False, pin_memory=True)

    if kreg == None:
        kreg = pick_kreg(paramtune_logits, alpha)
    if lamda == None:
        if lamda_criterion == "size":
            lamda = pick_lamda_size(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets)
        elif lamda_criterion == "adaptiveness":
            lamda = pick_lamda_adaptiveness(model, paramtune_loader, alpha, kreg, randomized, allow_zero_sets)
    return kreg, lamda, calib_logits

def get_violation(cmodel, loader_paramtune, strata, alpha):
    df = pd.DataFrame(columns=['size', 'correct'])
    for logit, target in loader_paramtune:
        # compute output
        output, S = cmodel(logit) # This is a 'dummy model' which takes logits, for efficiency.
        # measure accuracy and record loss
        size = np.array([x.size for x in S])
        I, _, _ = sort_sum(logit.numpy()) 
        correct = np.zeros_like(size)
        for j in range(correct.shape[0]):
            correct[j] = int( target[j] in list(S[j]) )
        batch_df = pd.DataFrame({'size': size, 'correct': correct})
        df = df.append(batch_df, ignore_index=True)
    wc_violation = 0
    for stratum in strata:
        temp_df = df[ (df['size'] >= stratum[0]) & (df['size'] <= stratum[1]) ]
        if len(temp_df) == 0:
            continue
        stratum_violation = abs(temp_df.correct.mean()-(1-alpha))
        wc_violation = max(wc_violation, stratum_violation)
    return wc_violation # the violation



class BCRCShapeLearner(nn.Module):
     
    def __init__(self, num_classes, budget_T=3):
        super().__init__()
         
        self.theta = nn.Parameter(torch.zeros(num_classes))
        self.budget_T = budget_T
        
    def s_theta(self, logits):
        
        scores = torch.softmax(logits + self.theta, dim=1)
        return 1.0 - scores

    def forward(self, logits, targets, S_cal_scalar, m, lamda, gamma, epsilon):
        s_val = self.s_theta(logits)
        
        # 1.  \tilde{\alpha}_\theta(X)  
        # 获取第 T 小的非一致性得分 (因为预算为 T)
        s_topT, _ = torch.topk(s_val, self.budget_T, dim=1, largest=False)
        s_T = s_topT[:, -1] 
        
        # e-value 
        alpha_bar = (S_cal_scalar + s_T) / (s_T * (m + 1) + 1e-8)
        alpha_bar = torch.clamp(alpha_bar, 1e-5, 0.999) 
        
        # 目标 f(\theta) = E[\tilde{\alpha}_\theta(X)] (式 3.15)
        f_theta = alpha_bar.mean()
        
        # 2. 计算鲁棒性约束的光滑近似 g(\theta) (式 3.16)
        s_true = s_val.gather(1, targets.view(-1, 1)).squeeze()
        E_true = s_true * (m + 1) / (S_cal_scalar + s_true + 1e-8)
        
        margin = (1.0 / alpha_bar) - E_true
        smooth_coverage = torch.sigmoid(gamma * margin) # 光滑近似
        
        g_theta = smooth_coverage.mean() - (1.0 - f_theta - epsilon)
        
        # 3. 拉格朗日函数 L(\theta, \lambda) (式 3.18)
        L = f_theta - lamda * g_theta
        
        return L, f_theta, g_theta

def train_bcrc_shape_parameter(calib_loader, num_classes, T_platt, budget_T=3, M=50, k_inner=5, lr_theta=0.01, lr_lambda=0.05):
    """ 对应论文 算法 3-1: BCRC 优化算法 """
    learner = BCRCShapeLearner(num_classes, budget_T).cuda()
    opt_theta = optim.Adam([learner.theta], lr=lr_theta)
    
    lamda, gamma, epsilon = 0.0, 10.0, 0.05
    m = len(calib_loader.dataset)
    
    # 提取所有校准集 Logits 用于全批量 GDA 优化
    all_logits, all_targets = [],[]
    for x, y in calib_loader:
        all_logits.append(x)
        all_targets.append(y)
    all_logits = (torch.cat(all_logits).cuda() / T_platt).detach()
    all_targets = torch.cat(all_targets).cuda()
    
    for epoch in range(M):
        theta_prev = learner.theta.clone().detach()
        
        with torch.no_grad():
            s_cal_all = learner.s_theta(all_logits)
            s_true_all = s_cal_all.gather(1, all_targets.view(-1, 1)).squeeze()
            S_cal_scalar = s_true_all.sum().item()
        
        # 内层循环更新 \theta
        for j in range(k_inner):
            opt_theta.zero_grad()
            L, f_theta, g_theta = learner(all_logits, all_targets, S_cal_scalar, m, lamda, gamma, epsilon)
            L.backward()
            opt_theta.step()
            
        # 外层更新 \lambda
        with torch.no_grad():
            _, _, g_theta_val = learner(all_logits, all_targets, S_cal_scalar, m, lamda, gamma, epsilon)
            lamda = max(0.0, lamda - lr_lambda * g_theta_val.item())
            
        if torch.norm(learner.theta - theta_prev) < 1e-4:
            break
            
    return learner.theta.detach().cpu().numpy()

class BCRCModelLogits(nn.Module):
    """ 对应论文第四章: 硬约束下的有限样本后向校准与鲁棒决策 """
    def __init__(self, calib_loader, budget_T=3):
        super(BCRCModelLogits, self).__init__()
        self.budget_T = budget_T
        self.m = len(calib_loader.dataset)
        
        # 1. Platt 温度缩放
        self.T_platt = platt_logits(self, calib_loader)
        num_classes = calib_loader.dataset[0][0].shape[0]
        
        # 2. 调用第三章学习几何形状参数 \hat{\theta}
        self.theta_hat = train_bcrc_shape_parameter(calib_loader, num_classes, self.T_platt.item(), budget_T)
        
        # 3. 计算 S_cal 与 \hat{\alpha}_{LOO}
        self.S_cal = 0.0
        alpha_loos =[]
        with torch.no_grad():
            for logits, targets in calib_loader:
                adjusted_logits = logits.detach().cpu().numpy() / self.T_platt.item() + self.theta_hat
                scores = softmax(adjusted_logits, axis=1)
                
                for i in range(len(targets)):
                    s_true = 1.0 - scores[i, targets[i].item()]
                    self.S_cal += s_true
                    
            for logits, targets in calib_loader:
                adjusted_logits = logits.detach().cpu().numpy() / self.T_platt.item() + self.theta_hat
                scores = softmax(adjusted_logits, axis=1)
                for i in range(len(targets)):
                    s_true = 1.0 - scores[i, targets[i].item()]
                    S_cal_minus_i = self.S_cal - s_true
                    s_sorted = np.sort(1.0 - scores[i]) 
                    s_T = s_sorted[self.budget_T - 1] 
                    E_j = s_T / ((S_cal_minus_i + s_T) / self.m)
                    alpha_loos.append(1.0 / E_j)
                    
        self.alpha_loo = np.mean(alpha_loos)

    def forward(self, logits, **kwargs):
        # 第四章: 测试时后向推导 (预算优先机制)
        with torch.no_grad():
            adjusted_logits = logits.detach().cpu().numpy() / self.T_platt.item() + self.theta_hat
            scores = softmax(adjusted_logits, axis=1)
            s_all = 1.0 - scores
            
            # 严格按照预算 T 输出候选集
            I = np.argsort(s_all, axis=1) 
            S = [I[i, :self.budget_T] for i in range(len(logits))] 
            
            # 计算自适应风险水平 \hat{\alpha}_T
            s_sorted = np.sort(s_all, axis=1)
            s_T = s_sorted[:, self.budget_T - 1] 
            E_T = s_T / ((self.S_cal + s_T) / (self.m + 1))
            alpha_T = 1.0 / E_T 
            
        return logits, S, alpha_T
