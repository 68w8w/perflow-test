import pdb
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import sys
import argparse
import torch
import numpy as np
from datasets import load_dataset
from transformers import GPT2TokenizerFast
from tqdm import tqdm

# ==========================================
# 1. 环境与路径设置
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# 尝试导入 diffusion 模块
try:
    from diffusion import graph_lib
    from diffusion import noise_lib
except ImportError:
    # 如果直接导入失败，尝试添加子目录
    sys.path.append(os.path.join(project_root, "diffusion"))
    try:
        import graph_lib
        import noise_lib
    except ImportError:
        print("❌ Error: Cannot import 'diffusion' modules.")
        print("Please check if 'project_root/diffusion' exists and contains graph_lib.py")
        sys.exit(1)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def main():
    parser = argparse.ArgumentParser(description="Step 1: Generate Noisy Data (Packed Strategy)")
    
    # 路径参数
    parser.add_argument("--save_dir", type=str, default=os.path.join(project_root, "data/teacher_inputs"), 
                        help="生成的数据保存到哪里")
    # 默认使用你之前的 local_gpt2_large 路径
    parser.add_argument("--model_path", type=str, default=os.path.join(project_root, "local_gpt2_large"), 
                        help="本地 GPT2 模型路径")

    # 数据集参数
    parser.add_argument("--dataset_name", type=str, default="wikitext", help="数据集名称")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1", help="数据集配置")
    parser.add_argument("--split", type=str, default="test", help="使用数据集的哪个部分")
    
    # 核心超参数
    parser.add_argument("--num_windows", type=int, default=8, help="将时间切分为多少个窗口")
    parser.add_argument("--batch_size", type=int, default=32, help="批处理大小")
    # 【关键】固定长度 1024，解决 tensor mismatch 问题
    parser.add_argument("--max_length", type=int, default=1024, help="固定切块长度 (Data Packing)")
    parser.add_argument("--max_samples", type=int, default=None, help="调试用：只处理前 N 个 Block")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    # 初始化
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = args.device
    print(f"🚀 Running on {device} | Strategy: Data Packing (Fixed Length={args.max_length})")
    
    # ==========================================
    # 2. 准备 Tokenizer & 数据
    # ==========================================
    print(f"\n[Initializing] Loading Tokenizer from: {args.model_path}")
    try:
        tokenizer = GPT2TokenizerFast.from_pretrained(args.model_path)
    except Exception as e:
        print(f"⚠️ Warning: Cannot load local model ({e}), trying to download 'gpt2'...")
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    # 确保有 pad_token (虽然 Packing 几乎不用 pad，但为了安全)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    vocab_size = tokenizer.vocab_size
    print(f"✅ Vocab Size: {vocab_size}")

    # 初始化噪声和图
    noise = noise_lib.LogLinearNoise().to(device)
    graph = graph_lib.Absorbing(vocab_size)

    # ----------------------------------------------------
    # 【核心逻辑】Data Packing (数据打包)
    # 1. 将所有文本 Tokenize
    # 2. 用 EOS 连接成一条长龙
    # 3. 切割成固定的 1024 长度
    # ----------------------------------------------------
    print(f"\n[Dataset] Loading {args.dataset_name} and Packing...")
    dataset = load_dataset(args.dataset_name, args.dataset_config, split=args.split)
    
    
    # 过滤空文本
    raw_texts = [x['text'] for x in dataset if len(x['text'].strip()) > 0]
    
    print("  - Tokenizing and Concatenating...")
    all_token_ids = []
    
    # 使用 batch_encode_plus 加速处理
    # add_special_tokens=False 因为我们要手动加 EOS
    batch_encoding = tokenizer(raw_texts, add_special_tokens=False)
    
    for ids in tqdm(batch_encoding['input_ids'], desc="Flattening"):
        all_token_ids.extend(ids)
        # 在每篇文章结尾加上 EOS，告诉模型这里断句了
        all_token_ids.append(tokenizer.eos_token_id)

    print(f"  - Total Tokens: {len(all_token_ids)}")

    # 计算可以切成多少个完整的 Block
    num_blocks = len(all_token_ids) // args.max_length
    total_length = num_blocks * args.max_length
    
    # 丢弃最后不足 1024 的那一点点尾巴
    all_token_ids = all_token_ids[:total_length]
    
    # 转为 Tensor 并 Reshape 为 [N, 1024]
    # 这样每个样本的长度绝对一致！
    packed_tensor = torch.tensor(all_token_ids, dtype=torch.long)
    packed_tensor = packed_tensor.view(-1, args.max_length)
    
    print(f"  - Packed Result: {packed_tensor.shape[0]} blocks of length {args.max_length}")
    
    if args.max_samples:
        packed_tensor = packed_tensor[:args.max_samples]
        print(f"  - Debug Mode: Keeping only first {args.max_samples} blocks")

    pdb.set_trace()

    # ==========================================
    # 3. 分窗口加噪
    # ==========================================
    timesteps = torch.linspace(0, 1, args.num_windows + 1).to(device)
    
    print(f"\n[Processing] Generating Noisy Data for {args.num_windows} Windows...")

    for win_idx in range(1, args.num_windows + 1):
        t_end_val = timesteps[win_idx]
        t_start_val = timesteps[win_idx-1]
        
        print(f"\n🪟 Window {win_idx}: t_end={t_end_val.item():.3f} -> t_start={t_start_val.item():.3f}")
        
        window_data_buffer = []
        num_total_blocks = packed_tensor.shape[0]
        
        for i in tqdm(range(0, num_total_blocks, args.batch_size), desc=f"Noising Win {win_idx}"):
            batch_x0 = packed_tensor[i : i + args.batch_size].to(device)
            t_end_tensor = t_end_val.expand(batch_x0.shape[0]).to(device)
            
            sigma_end, _ = noise(t_end_tensor)
            sigma_end = sigma_end[:, None] 
            pdb.set_trace()
            
            x_t_end = graph.sample_transition(batch_x0, sigma_end)
            
            for j in range(len(batch_x0)):
                record = {
                    "window_idx": win_idx,
                    "t_initial": t_end_val.item(),
                    "t_target": t_start_val.item(),
                    "input_tokens": x_t_end[j].cpu().clone(),
                    # 【新增】保存原始数据，用于后续计算生成准确率 (Accuracy)
                    "original_tokens": batch_x0[j].cpu().clone() 
                }
                window_data_buffer.append(record)
            
            pdb.set_trace()
        
        save_path = os.path.join(args.save_dir, f"window_{win_idx}_inputs.pt")
        torch.save(window_data_buffer, save_path)
        print(f"💾 Saved {len(window_data_buffer)} packed items to {save_path}")

    print(f"\n✨ All Done! Data saved to {args.save_dir}")

if __name__ == "__main__":
    main()