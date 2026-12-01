import tiktoken
import torch

import device_mac_util
from gpt2_load_util import load_pretrained_gpt


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id = 50256):
    model.eval()

    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    input_ids = input_ids[:min(max_length, supported_context_length)]

    input_ids += [pad_token_id] * (max_length - len(input_ids))

    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]

    predicted_labels = torch.argmax(logits, dim=-1).item()

    return "spam" if predicted_labels == 1 else "not spam"


def classify_review_with_state_model(text, device):
    base_config = {
        "vocab_size": 50257,  # Vocabulary size
        "context_length": 1024,  # Context length
        "drop_rate": 0.0,  # Dropout rate
        "qkv_bias": True  # Query-key-value bias
    }
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }
    base_config.update(model_configs["gpt2-small (124M)"])
    model = load_pretrained_gpt(base_config)
    num_classes = 2
    model.out_head = torch.nn.Linear(
        in_features=base_config["emb_dim"],
        out_features=num_classes
    )
    model_state_dict = torch.load("review_classifier.pth", map_location=device)
    model.load_state_dict(model_state_dict)
    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")

    return classify_review(text, model, tokenizer, device, max_length=120)

if __name__ == '__main__':
    curr_use_device = device_mac_util.get_mac_book_device()
    text_1 = (
        "You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award."
    )

    text_2 = (
        "Hey, just wanted to check if we're still on"
        " for dinner tonight? Let me know!"
    )
    print(classify_review_with_state_model(text_1, curr_use_device))
    print(classify_review_with_state_model(text_2, curr_use_device))