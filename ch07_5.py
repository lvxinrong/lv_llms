import json
import os
import time
from functools import partial

import requests
import tiktoken
import torch
from torch.utils.data import DataLoader

import calc_loss_util
import generate_text_util
import train_model_simple_py
import train_model_v2
from device_mac_util import get_mac_book_device
from generate_text_util import text_to_token_ids
from gpt2_load_util import load_pretrained_gpt
from gpt_model import GPTModel
from instrcution_dataset import format_input, InstructionDataset, custom_collate_fn
from lora_layer import replace_linear_with_lora
from plot_losses_util import plot_losses

# False：发现微调检查点就直接加载它、跳过训练；True：强制重新训练并覆盖检查点
RETRAIN = False


def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

CHOOSE_MODEL = "gpt2-medium (355M)"


def save_instruct_checkpoint(path, model, config, num_epochs,
                             train_losses, val_losses, tokens_seen):
    """保存微调后的权重 + 训练曲线，下次启动直接加载，不必重新训练。"""
    checkpoint = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": dict(config),
        "num_epochs": num_epochs,
        "train_losses": list(train_losses),
        "val_losses": list(val_losses),
        "tokens_seen": list(tokens_seen),
    }
    torch.save(checkpoint, path)
    size_gb = os.path.getsize(path) / 1e9
    print(f"已保存微调权重: {path} ({size_gb:.2f} GB)")


def load_instruct_checkpoint(path, config, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def build_loaders(train_data, val_data, tokenizer, device):
    customized_collate_fn = partial(
        custom_collate_fn,
        device=device,                          # batch 直接建在目标设备上
        allowed_max_length=BASE_CONFIG["context_length"]   # 不能超过 context_length
    )
    # MPS 下不要开多进程：数据是纯 Python 拼字符串，worker 开销比收益大
    num_workers = 0
    batch_size = 8
    train_loader = DataLoader(
        InstructionDataset(train_data, tokenizer),
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        InstructionDataset(val_data, tokenizer),
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def plot_training_curve(num_epochs, train_losses, val_losses, tokens_seen):
    if not train_losses:
        return
    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)


def generate_demo(model, tokenizer, device, prompt):
    model.eval()
    token_ids = generate_text_util.generate(
        model=model,
        idx=text_to_token_ids(prompt, tokenizer).to(device),
        max_new_tokens=35,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256,
    )
    print("-" * 60)
    print(generate_text_util.token_ids_to_text(token_ids, tokenizer))
    print("-" * 60)


def main():
    BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

    # 选择设备：CUDA > MPS > CPU（MPS 就是 Mac 的 GPU）
    device = get_mac_book_device()
    print(f"Using device: {device}")

    model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
    pretrained_path = f"gpt2_{model_size}.pth"
    instruct_path = f"gpt2_{model_size}_instruct.pth"

    tokenizer = tiktoken.get_encoding("gpt2")

    file_path = "instruction-data.json"
    url = (
        "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
        "/main/ch07/01_main-chapter-code/instruction-data.json"
    )
    data = download_and_load_file(file_path, url)
    print("Number of entries:", len(data))
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)  # 10% for testing
    val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]

    use_saved_checkpoint = os.path.exists(instruct_path) and not RETRAIN

    if use_saved_checkpoint:
        print(f"发现已微调权重，直接加载并跳过训练: {instruct_path}")
        model, checkpoint = load_instruct_checkpoint(instruct_path, BASE_CONFIG, device)
        num_epochs = checkpoint.get("num_epochs", 2)
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])
        tokens_seen = checkpoint.get("tokens_seen", [])
    else:
        assert os.path.exists(pretrained_path), \
            f"先运行: python gpt2_convert_once.py {model_size}"
        # 权重先加载到 CPU 再整体搬到目标设备，比直接 map_location="mps" 更稳
        model = load_pretrained_gpt(BASE_CONFIG, pretrained_path, device=device)

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total trainable parameters before: {total_params:,}")

        for param in model.parameters():
            param.requires_grad = False

        replace_linear_with_lora(model, rank=16, alpha=16)

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total trainable parameters after: {total_params:,}")

        model.to(device)

        train_loader, val_loader = build_loaders(train_data, val_data, tokenizer, device)

        start_time = time.time()
        torch.manual_seed(123)
        if device.type == "mps":
            torch.mps.manual_seed(123)   # MPS 有独立随机数发生器，dropout/采样也要固定
        # optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=2e-4,  # 顺手把 peak 从 5e-5 提到 1e-4
            weight_decay=0.1
        )
        num_epochs = 4

        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(0.2 * total_steps)
        train_losses, val_losses, tokens_seen = train_model_v2.train_model(
            model, train_loader, val_loader, optimizer, device, n_epochs=num_epochs,
            eval_freq=5, eval_iter=5, start_context=format_input(val_data[0]),
            tokenizer=tokenizer, warmup_steps=warmup_steps, initial_lr=1e-05, min_lr=1e-6
        )

        if device.type == "mps":
            torch.mps.synchronize()      # 等 GPU 队列排空，耗时才是真实耗时
        execution_time_minutes = (time.time() - start_time) / 60
        print(f"Training completed in {execution_time_minutes:.2f} minutes.")

        # 训练结束立刻落盘，下次直接加载
        save_instruct_checkpoint(
            instruct_path, model, BASE_CONFIG, num_epochs,
            train_losses, val_losses, tokens_seen
        )

    plot_training_curve(num_epochs, train_losses, val_losses, tokens_seen)

    # 快速验证生成效果（加载检查点时也会跑）
    torch.manual_seed(123)
    generate_demo(model, tokenizer, device, format_input(val_data[0]))


if __name__ == '__main__':
    main()
