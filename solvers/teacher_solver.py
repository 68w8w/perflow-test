import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
import torch.nn.functional as F

# ==========================================
# 1. 核心工具: 内存优化版采样 (防止 OOM)
# ==========================================
def sample_categorical(categorical_probs, generator=None):
    """
    从分类分布中采样 (Gumbel-Max Trick) - 内存优化版
    将 [B, L, V] 的大张量分块处理，避免一次性分配巨大的噪声张量
    """
    batch_size, seq_len, vocab_size = categorical_probs.shape
    device = categorical_probs.device
    
    sampled_ids = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    chunk_size = 128 # 分块大小
    
    for i in range(0, seq_len, chunk_size):
        end = min(i + chunk_size, seq_len)
        probs_chunk = categorical_probs[:, i:end, :]
        u = torch.rand(probs_chunk.shape, generator=generator, device=device)
        gumbel_noise = -torch.log(-torch.log(u + 1e-10) + 1e-10)
        sampled_ids[:, i:end] = torch.argmax(probs_chunk + gumbel_noise, dim=-1)
        del probs_chunk, u, gumbel_noise
    
    return sampled_ids

# ==========================================
# 2. Teacher 适配器 (Wrapper)
# ==========================================
class LSDSchedulerWrapper:
    """
    负责将 graph_lib/noise_lib 的底层逻辑封装成 Solver 可用的接口
    """
    def __init__(self, noise, graph, device):
        self.noise = noise
        self.graph = graph
        self.device = device
        self.num_vocabs = graph.dim
        
        # 自动获取或推断 mask_token_id
        if hasattr(graph, 'mask_token_id'):
            self.mask_token_id = graph.mask_token_id
        else:
            self.mask_token_id = self.num_vocabs - 1

    def sigma_bar(self, t):
        # 模型输入: [B]
        sigma, _ = self.noise(t)
        return sigma 
    
    def sigma(self, t):
        # 计算概率: [B, 1, 1]
        sigma, _ = self.noise(t)
        return sigma.view(-1, 1, 1)

    def output_to_score(self, model_output, t):
        return model_output

    def Q_tilde(self, xt, score):
        # P(x_0 | x_t) = Softmax(Score)
        return torch.softmax(score, dim=-1)

    def step(self, model_output, xt, t_curr, t_next, generator=None):
        """真实的 Teacher Euler Step"""
        # 1. 准备 Sigma
        sigma_curr = self.sigma(t_curr)
        sigma_next = self.sigma(t_next)
        
        # 2. 预测 x0 分布 (Distillation Target)
        x0_logits = model_output
        x0_probs = torch.softmax(x0_logits, dim=-1)
        
        # 3. 计算 Update 概率
        is_mask = (xt == self.mask_token_id)
        denom = sigma_curr + 1e-6
        unmask_prob = 1.0 - (sigma_next / denom)
        unmask_prob = torch.clamp(unmask_prob, 0.0, 1.0)
        
        # 4. 执行采样更新
        # 4.1 决定 Unmask 位置
        rand_mask = torch.rand_like(xt.float().unsqueeze(-1))
        should_unmask = (rand_mask < unmask_prob) & is_mask.unsqueeze(-1)
        
        # 4.2 采样新 Token (调用上面的内存优化版函数)
        sampled_tokens = sample_categorical(x0_probs, generator=generator)
        
        # 4.3 组合状态
        xt_next = torch.where(should_unmask.squeeze(-1), sampled_tokens, xt)
        
        class StepOutput:
            def __init__(self, xt, xt_prob):
                self.xt = xt_next
                self.xt_prob = x0_probs 
        
        return StepOutput(xt_next, x0_probs)

# ==========================================
# 3. Teacher Euler 采样循环
# ==========================================
def run_teacher_euler_window(model, scheduler, x_start, t_start, t_end, steps=32):
    """
    运行 Teacher 在指定窗口内的多步 Euler 轨迹
    """
    xt = x_start.clone()
    device = xt.device
    timesteps = torch.linspace(t_start, t_end, steps + 1).to(device)
    
    final_target = None
    
    with torch.no_grad():
        for i in range(steps):
            t_curr = timesteps[i]
            t_next = timesteps[i+1]
            
            t_curr_tensor = t_curr.repeat(xt.shape[0])
            t_next_tensor = t_next.repeat(xt.shape[0])
            
            # 模型预测
            sigma_bar_flat = scheduler.sigma_bar(t_curr_tensor) 
            model_output = model(xt, sigma_bar_flat)
            
            # Euler Step
            out = scheduler.step(model_output, xt, t_curr_tensor, t_next_tensor)
            xt = out.xt 
            
            # 记录最后一步的目标
            if i == steps - 1:
                # 显式 detach 防止计算图残留
                final_target = out.xt_prob.detach()
            
            # 清理中间变量
            del model_output, out
            
    return final_target