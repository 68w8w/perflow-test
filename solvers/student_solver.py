import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
import torch.nn as nn
import torch.nn.functional as F

class StudentSolverDiscrete(nn.Module):
    """
    Student Solver: 学习一组系数 (coeffs) 来拟合 Teacher 的多步去噪结果
    """
    def __init__(self, scheduler, num_windows=8, device="cuda"):
        super().__init__()
        self.scheduler = scheduler
        self.num_windows = num_windows
        # 核心可学习参数: 每个窗口一个系数
        self.coeffs = nn.Parameter(torch.ones(num_windows)).requires_grad_(True)
        self.num_vocabs = scheduler.num_vocabs
        self.device = device

    def forward(self, xt, score_model, window_idx, t_start, t_end):
        batch_size = xt.shape[0]
        
        t_curr = torch.tensor([t_start], device=self.device).repeat(batch_size)
        step_size = t_start - t_end
        
        # 1. 模型前向
        sigma_bar = self.scheduler.sigma_bar(t_curr)
        model_output = score_model(xt, sigma_bar)
        
        # 2. 系数调整 (PeRFlow/LSD 核心)
        model_output = model_output * self.coeffs[window_idx]
        
        # 3. 计算预测分布 (One-Step Prediction)
        score = self.scheduler.output_to_score(model_output, t=t_curr)
        rev_rate = self.scheduler.sigma(t_curr) * self.scheduler.Q_tilde(xt, score)
        
        identity = F.one_hot(xt, num_classes=self.num_vocabs).to(rev_rate.dtype)
        
        # P_student = Identity + dt * Rate
        xt_prob = identity + step_size * rev_rate
        
        return xt_prob