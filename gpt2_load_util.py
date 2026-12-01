import torch
from gpt_model import GPTModel


def load_pretrained_gpt(config, weights_path="gpt2_335M.pth", device="cpu"):
    model = GPTModel(config)
    # 先加载到 CPU（稳定、兼容 weights_only），再整体搬到目标设备
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model