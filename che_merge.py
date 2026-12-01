import copy, torch

import tiktoken

from ch07_7 import load_instruct_model
from device_mac_util import get_mac_book_device
from generate_text_util import text_to_token_ids
from gpt_model import GPTModel
from lora_layer import LinearWithLoRA, replace_linear_with_lora

CHECKPOINT_PATH = "gpt2_355M_instruct.pth"

def load_instruct_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(checkpoint["config"]).to(device)   # config 从检查点里取
    replace_linear_with_lora(model, rank=16, alpha=16)  # 先包结构
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()                                        # 关掉 dropout
    return model, checkpoint

device = get_mac_book_device()
print(f"Using device: {device}")

model, checkpoint = load_instruct_model(CHECKPOINT_PATH, device)
model.to(device)


tokenizer = tiktoken.get_encoding("gpt2")


# 1. 合并前，固定一个输入，记录输出
idx = text_to_token_ids("Below is an instruction...", tokenizer).to(device)
with torch.no_grad():
    before = model(idx)

# 2. 遍历合并（注意转置：nn.Linear 的 weight 是 (out, in)，A@B 是 (in, out)）
with torch.no_grad():
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            module.linear.weight += (module.lora.alpha / module.lora.rank) * (module.lora.A @ module.lora.B).T
            module.lora.B.zero_()  # 搬家完毕，旧路径断电


# 3. 合并后同一输入，对比
with torch.no_grad():
    after = model(idx)
print("最大差异:", (before - after).abs().max().item())  # 应该 < 1e-4