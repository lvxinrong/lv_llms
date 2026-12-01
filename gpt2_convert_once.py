# gpt2_convert_once.py
import os
import torch

MODEL_CONFIGS = {
    "124M":  {"emb_dim": 768,  "n_layers": 12, "n_heads": 12},
    "355M":  {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "774M":  {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}


def convert(model_size="355M", out_path=None):
    out_path = out_path or f"gpt2_{model_size}.pth"
    if os.path.exists(out_path):
        print(f"[skip] {out_path} 已存在")
        return out_path

    # 延迟导入，避免正常加载时也把 tensorflow 拖进来
    from gpt_download import download_and_load_gpt2
    from gpt_model import GPTModel
    from load_weigths_into_gpt_util import load_weights_into_gpt

    cfg = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,        # 只影响 forward，不影响 state_dict
        "qkv_bias": True,
        **MODEL_CONFIGS[model_size],
    }

    print(f"loading TF checkpoint for {model_size} ...")
    _, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

    print("converting to PyTorch ...")
    model = GPTModel(cfg)
    load_weights_into_gpt(model, params)
    model.eval()

    torch.save(model.state_dict(), out_path)
    print(f"[saved] {out_path}  ({os.path.getsize(out_path) / 1e9:.2f} GB)")
    return out_path


if __name__ == "__main__":
    import sys
    convert(sys.argv[1] if len(sys.argv) > 1 else "355M")