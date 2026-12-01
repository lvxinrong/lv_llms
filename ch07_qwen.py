import json
import os
import time

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from instrcution_dataset import format_input

MODEL_NAME = "Qwen/Qwen2.5-1.5B"          # 注意：base，不是 Instruct
DATA_PATH = "instruction-data.json"
# ADAPTER_DIR = "qwen2.5-1.5b-alpaca-lora"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# —— 先跑小参数冒烟，通了再放大 ——
MAX_LEN = 512
BATCH_SIZE = 4
GRAD_ACCUM = 2
NUM_EPOCHS = 1
LR = 1e-4
MAX_NEW_TOKENS = 128
EVAL_SAMPLES = 110        # 原来 r=16, alpha=32
TAG = "lr1e4_ep1_r8"
ADAPTER_DIR = f"qwen2.5-1.5b-alpaca-lora-{TAG}"


class AlpacaDataset(Dataset):
    def __init__(self, entries, tokenizer, max_len=MAX_LEN):
        self.items = []
        for e in entries:
            prompt = format_input(e) + "\n\n### Response:\n"
            answer = e["output"] + tokenizer.eos_token
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels)}

def collate_fn(batch, pad_id):
    max_len = max((len(b["input_ids"]) for b in batch))
    input_ids, labels, masks = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = max_len - n
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id)]))
        labels.append(torch.cat([b["labels"], torch.full((pad,), -100)]))
        masks.append(torch.cat([torch.ones(n), torch.zeros(pad)]))

    return {
        "input_ids": torch.stack(input_ids).long(),
        "labels": torch.stack(labels).long(),
        "attention_mask": torch.stack(masks).long(),
    }

@torch.no_grad()
def generate_response(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample = False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    new_ids = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()

def evaluate(model, tokenizer, test_data, out_path):
    model.eval()
    results = []
    t0 = time.time()
    for i, e in enumerate(test_data[:EVAL_SAMPLES], 1):
        prompt = format_input(e) + "\n\n### Response:\n"
        resp = generate_response(model, tokenizer, prompt)
        results.append({**e, "model_response": resp})
        if i % 10 == 0:
            print(f"  [{i}/{EVAL_SAMPLES}] {time.time() - t0:.0f}s")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"saved -> {out_path}")

def main():
    torch.manual_seed(123)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = json.load(open(DATA_PATH, encoding="utf-8"))
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]

    print("loading model ...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model.to(DEVICE)
    model.config.use_cache = False

    # ① 对照组：base 模型直接生成
    if not os.path.exists("qwen-base-with-response.json"):
        print("evaluating BASE model ...")
        evaluate(model, tokenizer, test_data, "qwen-base-with-response.json")

    # ② 挂 LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model=get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_loader = DataLoader(
        AlpacaDataset(train_data, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR
    )

    # train
    model.train()
    step = 0
    for epoch in range(NUM_EPOCHS):
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss / GRAD_ACCUM
            loss.backward()
            step += 1
            if step % GRAD_ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 20 == 0:
                print(f"epoch {epoch + 1} step {step} loss {loss.item() * GRAD_ACCUM:.4f}")

        model.save_pretrained(ADAPTER_DIR)
        tokenizer.save_pretrained(ADAPTER_DIR)
        print(f"epoch {epoch + 1} done, adapter saved")

    model.config.use_cache = True
    evaluate(model, tokenizer, test_data, f"qwen-sft-{TAG}-with-response.json")

if __name__ == '__main__':
    main()