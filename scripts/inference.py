import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from transformers import GPT2TokenizerFast, GPT2LMHeadModel  # 新增 GPT2LMHeadModel

# ==========================================
# 0. 环境设置
# ==========================================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# 导入模块
try:
    from diffusion import graph_lib, noise_lib
    from solvers.teacher_solver import LSDSchedulerWrapper, sample_categorical
    from solvers.student_solver import StudentSolverDiscrete
    from model.transformer import SEDD
except ImportError:
    print("❌ Error: Modules not found. Please ensure 'solvers/', 'diffusion/', 'model/' exist.")
    sys.exit(1)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

# ==========================================
# 1. PPL 计算函数 (复用 LSD eval.py 逻辑)
# ==========================================
@torch.no_grad()
def eval_ppl(samples, eval_model, eval_batch_size=4):
    """
    评估生成样本的困惑度（PPL）
    samples: [B, L] - 生成的token序列
    eval_model: 评估用的语言模型（如GPT2-large）
    """
    device = eval_model.device
    ppls = []
    num_batches = (samples.shape[0] + eval_batch_size - 1) // eval_batch_size
    
    # 确保样本在正确的设备上
    samples = samples.to(device)
    
    print(f"Evaluating PPL on {len(samples)} samples...")
    for i in tqdm(range(num_batches), desc='Evaluating PPL', leave=False):
        # 取出一个 batch
        s = samples[i*eval_batch_size : (i+1)*eval_batch_size]
        
        # 计算模型输出
        # labels=s 会让模型内部计算标准的 Causal LM Loss
        outputs = eval_model(s, labels=s)
        logits = outputs.logits
        
        # 手动计算 PPL 以确保准确性 (与 LSD eval.py 逻辑保持一致)
        # Shift logits and labels: 预测下一个 token
        # logits: [B, L, V] -> [B, L-1, V]
        # labels: [B, L] -> [B, L-1] (取后一个作为目标)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = s[..., 1:].contiguous()
        
        # 计算交叉熵损失 (reduction='none' 保留每个样本的 loss)
        loss = F.cross_entropy(
            shift_logits.transpose(1, 2), # [B, V, L-1]
            shift_labels,                 # [B, L-1]
            reduction="none"
        )
        
        # PPL = exp(mean_loss_over_sequence)
        # 先对序列维度求均值，再 exp，最后对 batch 求均值
        ppl_batch = loss.mean(dim=-1).exp()
        
        ppls.extend(ppl_batch.tolist())
    
    return ppls

# ==========================================
# 2. 核心生成逻辑 (Chain Windows)
# ==========================================
@torch.no_grad()
def generate_samples(student, teacher, scheduler, num_samples, num_windows, device):
    """
    全流程推理：从纯噪声(Mask)开始，经过 N 个窗口的去噪，生成文本
    """
    # 1. 初始化纯噪声 (All Mask)
    mask_token_id = scheduler.mask_token_id
    length = 1024 
    x_curr = torch.full((num_samples, length), mask_token_id, device=device, dtype=torch.long)
    
    # 2. 定义时间步 (从 1.0 到 0.0)
    # timesteps[0]=1.0 (纯噪), timesteps[-1]=0.0 (纯净)
    timesteps = torch.linspace(1.0, 0.0, num_windows + 1).to(device)
    
    print(f"Generating {num_samples} samples...")
    
    # 3. 【核心修复】正序遍历窗口 (从 High Noise -> Low Noise)
    # i = 0 (Window 1): t=1.0 -> 0.875
    # ...
    # i = 7 (Window 8): t=0.125 -> 0.0
    for i in tqdm(range(num_windows), desc="Sampling Windows", leave=False):
        t_start = timesteps[i]     # 当前时间 (大，如 1.0)
        t_end = timesteps[i+1]     # 目标时间 (小，如 0.875)
        
        # Student 参数索引对应窗口下标 (0..7)
        win_param_idx = i
        
        # --- Student 预测 ---
        xt_prob = student.forward(x_curr, teacher, win_param_idx, t_start, t_end)
        
        # --- 采样 ---
        xt_prob = torch.clamp(xt_prob, min=0.0)
        xt_prob = xt_prob / (xt_prob.sum(dim=-1, keepdim=True) + 1e-6)
        
        x_next = sample_categorical(xt_prob)
        x_curr = x_next
        
    return x_curr

# ==========================================
# 3. 主流程
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="Teacher 权重")
    parser.add_argument("--student_ckpt", type=str, required=True, help="训练好的 Student 权重")
    parser.add_argument("--model_config", type=str, default="small")
    parser.add_argument("--num_windows", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4, help="生成时的 Batch Size")
    parser.add_argument("--num_samples", type=int, default=10, help="总共生成多少条")
    parser.add_argument("--output_file", type=str, default="generated_samples.txt")
    
    # 新增 PPL 评估参数
    parser.add_argument("--eval_model_name", type=str, default="gpt2-large", help="用于评估PPL的模型 (LSD使用gpt2-large)")
    parser.add_argument("--eval_batch_size", type=int, default=4, help="PPL评估时的Batch Size")
    
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    device = args.device
    set_seed(42)
    
    # ---------------------------
    # 加载组件
    # ---------------------------
    print("Loading components...")
    noise = noise_lib.LogLinearNoise().to(device)
    graph = graph_lib.Absorbing(50257)
    scheduler = LSDSchedulerWrapper(noise, graph, device)
    
    try:
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    except:
        tokenizer = GPT2TokenizerFast.from_pretrained(args.eval_model_name)
        
    # ---------------------------
    # 加载 Teacher (Backbone)
    # ---------------------------
    print(f"Loading Teacher ({args.model_config})...")
    class Config:
        class graph: type="absorb"
        tokens=50257
        class model:
            hidden_size=768 if args.model_config == "small" else 1024
            cond_dim=128
            length=1024
            n_blocks=12 if args.model_config == "small" else 24
            n_heads=12 if args.model_config == "small" else 16
            scale_by_sigma=True
            dropout=0.0
            
    teacher_model = SEDD(Config()).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=device)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    teacher_model.load_state_dict(new_state_dict)
    teacher_model.eval()
    
    # ---------------------------
    # 加载 Student
    # ---------------------------
    print(f"Loading Student from {args.student_ckpt}...")
    student_solver = StudentSolverDiscrete(scheduler, num_windows=args.num_windows, device=device).to(device)
    student_ckpt = torch.load(args.student_ckpt, map_location=device)
    
    if 'state_dict' in student_ckpt:
        student_solver.load_state_dict(student_ckpt['state_dict'])
    elif isinstance(student_ckpt, dict) and 'coeffs' in student_ckpt:
        student_solver.coeffs.data = student_ckpt['coeffs']
    else:
        student_solver.load_state_dict(student_ckpt)
        
    print(f"Student Coeffs: {student_solver.coeffs.data.cpu().numpy()}")
    student_solver.eval()
    
    # ---------------------------
    # 1. 执行生成
    # ---------------------------
    all_generated_tokens = []
    
    num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    
    print(f"\n🚀 Start Generating {args.num_samples} samples...")
    for i in range(num_batches):
        curr_batch_size = min(args.batch_size, args.num_samples - i*args.batch_size)
        
        batch_tokens = generate_samples(
            student_solver, teacher_model, scheduler, 
            num_samples=curr_batch_size, 
            num_windows=args.num_windows, 
            device=device
        )
        all_generated_tokens.append(batch_tokens.cpu()) # 移回 CPU 以节省显存
        
        # 简单清理
        torch.cuda.empty_cache()
    
    all_tokens = torch.cat(all_generated_tokens, dim=0)
    
    # ---------------------------
    # 2. 保存文本
    # ---------------------------
    print(f"\n📉 Evaluating PPL with {args.eval_model_name}...")
    
    # 释放显存
    del teacher_model, student_solver
    torch.cuda.empty_cache()
    
    try:
        eval_model = GPT2LMHeadModel.from_pretrained(args.eval_model_name).to(device)
        eval_model.eval()
        
        # 【核心修复】检查并替换越界的 Token ID
        vocab_size = eval_model.config.vocab_size # 50257
        
        # 统计有多少 mask token (ID >= 50257)
        invalid_mask = all_tokens >= vocab_size
        num_invalid = invalid_mask.sum().item()
        
        if num_invalid > 0:
            print(f"⚠️ Warning: Found {num_invalid} tokens out of vocabulary range (>= {vocab_size}).")
            print(f"   These are likely leftover MASK tokens. Replacing them with EOS (50256) for PPL calculation.")
            
            # 将所有 >= 50257 的 token 替换为 EOS (50256)
            # 这样既不会报错，也能反映出模型没生成完的事实（文本会截断）
            all_tokens[invalid_mask] = 50256 # 50256 is usually EOS for GPT2
        
        # 计算 PPL
        ppl_results = eval_ppl(all_tokens, eval_model, args.eval_batch_size)
        
        mean_ppl = np.mean(ppl_results)
        std_ppl = np.std(ppl_results)
        min_ppl = np.min(ppl_results)
        max_ppl = np.max(ppl_results)
        
        print("\n" + "="*40)
        print(f"📊 PPL Evaluation Results ({args.eval_model_name})")
        print("="*40)
        print(f"Num Samples: {len(ppl_results)}")
        print(f"Mean PPL:    {mean_ppl:.4f}")
        print(f"Std PPL:     {std_ppl:.4f}")
        print("="*40 + "\n")
        
        # 追加保存 PPL 结果到文件
        with open(args.output_file, "a", encoding="utf-8") as f:
            f.write(f"\n\n[PPL Evaluation Results]\n")
            f.write(f"Model: {args.eval_model_name}\n")
            f.write(f"Mean PPL: {mean_ppl:.4f}\n")
            f.write(f"Std PPL:  {std_ppl:.4f}\n")
            
    except Exception as e:
        print(f"⚠️ Failed to calculate PPL: {e}")
        print("Please check if 'gpt2-large' is accessible or if memory is sufficient.")

if __name__ == "__main__":
    main()