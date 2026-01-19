import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ==========================================
# 0. 环境与路径设置
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# 导入 diffusion
try:
    from diffusion import graph_lib, noise_lib
except ImportError:
    sys.path.append(os.path.join(project_root, "diffusion"))
    from diffusion import graph_lib, noise_lib

# 导入 Solvers (从 solvers 文件夹)
try:
    from solvers.teacher_solver import LSDSchedulerWrapper, run_teacher_euler_window
    from solvers.student_solver import StudentSolverDiscrete
except ImportError:
    print("❌ Error: Cannot import solvers. Please check 'solvers/' directory.")
    sys.exit(1)

# 导入 SEDD
try:
    from model.transformer import SEDD
except ImportError:
    print("❌ Error: Cannot import SEDD model.")
    sys.exit(1)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # np.random.seed(seed) # 如果需要

def compute_loss(yt_prob, student_output):
    """KL Divergence Loss"""
    eps = 1e-6
    student_output = torch.clamp(student_output, min=0.0)
    student_prob = student_output / (student_output.sum(dim=-1, keepdim=True) + eps)
    teacher_prob = yt_prob 
    loss = torch.sum(student_prob * (torch.log(student_prob + eps) - torch.log(teacher_prob + eps)), dim=-1)
    return loss.mean()

def main():
    parser = argparse.ArgumentParser()
    # ... (参数保持不变) ...
    parser.add_argument("--data_dir", type=str, default=os.path.join(project_root, "data/teacher_inputs"))
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--model_config", type=str, default="small")
    parser.add_argument("--gen_targets", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--num_windows", type=int, default=8)
    parser.add_argument("--teacher_steps", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    device = args.device
    set_seed(42)
    
    print(f"🚀 Running LSD Training on {device}")
    
    # 1. 初始化
    noise = noise_lib.LogLinearNoise().to(device)
    graph = graph_lib.Absorbing(50257) 
    scheduler = LSDSchedulerWrapper(noise, graph, device)
    
    # 2. 加载 Teacher
    # ... (加载 Teacher 模型的代码保持不变) ...
    # 为了节省篇幅，这里省略 Teacher Config 定义部分，请直接复用之前的 Config 代码
    print(f"[Model] Loading Teacher ({args.model_config})...")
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

    # 3. Step 2a: Generate Targets
    if args.gen_targets:
        # ... (逻辑保持不变，确保使用了 run_teacher_euler_window) ...
        # 注意：这里直接调用 from solvers 导入的 run_teacher_euler_window
        print(f"\n[Step 2a] Generating Targets...")
        for win_idx in range(1, args.num_windows + 1):
            input_file = os.path.join(args.data_dir, f"window_{win_idx}_inputs.pt")
            target_file = os.path.join(args.data_dir, f"window_{win_idx}_targets.pt")
            if not os.path.exists(input_file): continue
            
            data_list = torch.load(input_file, map_location="cpu")
            all_targets = []
            
            for i in tqdm(range(0, len(data_list), args.batch_size)):
                batch_items = data_list[i : i + args.batch_size]
                batch_x = torch.stack([d['input_tokens'] for d in batch_items]).to(device)
                t_start = batch_items[0]['t_initial']
                t_end = batch_items[0]['t_target']
                
                target_prob = run_teacher_euler_window(
                    teacher_model, scheduler, batch_x, t_start, t_end, steps=args.teacher_steps
                )
                all_targets.append(target_prob.cpu())
                del target_prob, batch_x
                torch.cuda.empty_cache()
                
            torch.save(torch.cat(all_targets), target_file)
            print(f"💾 Saved targets to {target_file}")
            del data_list, all_targets
            gc.collect()

    # 4. Step 2b: Train Student
    if args.train:
        # ... (逻辑保持不变) ...
        # 注意：StudentSolverDiscrete 也是从 solvers 导入的
        print(f"\n[Step 2b] Training Student...")
        student_solver = StudentSolverDiscrete(scheduler, num_windows=args.num_windows, device=device).to(device)
        optimizer = torch.optim.Adam([student_solver.coeffs], lr=args.lr)
        
        for epoch in range(args.epochs):
            total_loss = 0
            count = 0
            for win_idx in range(1, args.num_windows + 1):
                input_file = os.path.join(args.data_dir, f"window_{win_idx}_inputs.pt")
                target_file = os.path.join(args.data_dir, f"window_{win_idx}_targets.pt")
                if not os.path.exists(input_file): continue
                
                # ... (数据加载和训练循环保持不变) ...
                inputs = torch.stack([d['input_tokens'] for d in torch.load(input_file)])
                targets = torch.load(target_file)
                dataset = TensorDataset(inputs, targets)
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
                t_start = torch.load(input_file)[0]['t_initial']
                t_end = torch.load(input_file)[0]['t_target']
                
                pbar = tqdm(loader, desc=f"Ep{epoch+1} Win{win_idx}", leave=False)
                for bx, by in pbar:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    student_dist = student_solver(bx, teacher_model, win_idx-1, t_start, t_end)
                    loss = compute_loss(by, student_dist)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    count += 1
                    pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                
                del inputs, targets, dataset, loader
                torch.cuda.empty_cache()
            
            avg_loss = total_loss / count if count > 0 else 0
            print(f"Epoch {epoch+1} Avg Loss: {avg_loss:.4f} | Coeffs: {student_solver.coeffs.data.cpu().numpy()}")
            torch.save(student_solver.state_dict(), os.path.join(args.data_dir, "student_latest.pt"))

if __name__ == "__main__":
    main()