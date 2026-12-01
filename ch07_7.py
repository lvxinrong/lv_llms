import json

import tiktoken
import torch

import generate_text_util
from ch07_5 import BASE_CONFIG
from device_mac_util import get_mac_book_device
from generate_text_util import text_to_token_ids, token_ids_to_text
from gpt_model import GPTModel
from instrcution_dataset import format_input
from tqdm import tqdm

from lora_layer import replace_linear_with_lora

CHECKPOINT_PATH = "gpt2_355M_instruct.pth"


def load_instruct_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(checkpoint["config"]).to(device)   # config 从检查点里取
    replace_linear_with_lora(model, rank=16, alpha=16)  # 先包结构
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()                                        # 关掉 dropout
    return model, checkpoint


def main():
    device = get_mac_book_device()
    print(f"Using device: {device}")

    model, checkpoint = load_instruct_model(CHECKPOINT_PATH, device)
    print("加载成功，config =", checkpoint["config"])
    print("已训练 epoch:", checkpoint.get("num_epochs"))

    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")

    data = json.load(open("instruction-data.json", encoding="utf-8"))
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    test_data = data[train_portion:train_portion + test_portion]

    # for entry in test_data[:3]:
    #     input_text = format_input(entry)
    #     token_ids = generate_text_util.generate(
    #         model = model,
    #         idx = text_to_token_ids(input_text, tokenizer).to(device),
    #         max_new_tokens = 256,
    #         context_size = BASE_CONFIG["context_length"],
    #         eos_id=50256
    #     )
    #
    #     generated_text = token_ids_to_text(token_ids, tokenizer)
    #
    #     response_text = (
    #         generated_text[len(input_text):]
    #         .replace("### Response:", "")
    #         .strip()
    #     )
    #
    #     print(input_text)
    #     print(f"\nCorrect response:\n>> {entry['output']}")
    #     print(f"\nModel response:\n>> {response_text.strip()}")
    #     print("-------------------------------------")
    generate_test_data_response(model, test_data, tokenizer, device)



def generate_test_data_response(model, test_data, tokenizer, device):
    for i, entry in tqdm(enumerate(test_data), total= len(test_data)):
        input_text = format_input(entry)

        token_ids = generate_text_util.generate(
            model=model,
            idx=text_to_token_ids(input_text, tokenizer).to(device),
            max_new_tokens=256,
            context_size=BASE_CONFIG["context_length"],
            eos_id=50256
        )
        generated_text = token_ids_to_text(token_ids, tokenizer)

        response_text = (
            generated_text[len(input_text):]
            .replace("### Response:", "")
            .strip()
        )

        test_data[i]["model_response"] = response_text

    with open("instruction-data-with-response.json", "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=4)


if __name__ == "__main__":
    main()