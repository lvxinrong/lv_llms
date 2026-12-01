import tiktoken
import torch

from calc_loss_util import calc_loss_loader
from generate_text_util import generate_text_simple, text_to_token_ids, token_ids_to_text
from gpt_config_124m import GPT_CONFIG_124M
from gpt_model import GPTModel

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()

start_context = "Every effort moves you"
tokenizer = tiktoken.get_encoding("gpt2")
token_ids = generate_text_simple(
    model = model,
    idx = text_to_token_ids(start_context, tokenizer),
    max_new_tokens = 10,
    context_size = GPT_CONFIG_124M["context_length"],
)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))

inputs = torch.tensor([[16833, 3626, 6100],    # ["every effort moves",
                       [40,    1107, 588]])    #  "I really like"]

targets = torch.tensor([[3626, 6100, 345],     # [" effort moves you",
                        [1107, 588, 11311]])   #  " really like chocolate"]

with torch.no_grad():
    logits = model(inputs)

probas = torch.softmax(logits, dim=-1) # probas.shape = (2, 3, 50257)
print(probas.shape)

# token_ids = torch.argmax(probas, dim=-1, keepdim=True)
# print("Token IDs:\n", token_ids)
#
# print(f"Target batch 1: { token_ids_to_text(targets[0], tokenizer)}")
# print(f"Output batch 1: { token_ids_to_text(token_ids[0].flatten(), tokenizer)}")

text_idx = 0
print("target text_idx:", targets[text_idx])
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("Text 1:", target_probas_1)
print("target_probas:", target_probas_1.shape)

text_idx = 1
target_probas_2 = probas[text_idx, [0,1, 2], targets[text_idx]]
print("Text 2:", target_probas_2)

log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
print("Log probas:", log_probas)

avg_log_probas = torch.mean(log_probas)
print("Average log probas:", avg_log_probas)

neg_avg_log_probas = avg_log_probas * -1
print("Negative log probas:", neg_avg_log_probas)

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)

logits_flat = logits.flatten(0, 1)
targets_flat = targets.flatten()
print("Flatten Logits:", logits_flat.shape)
print("Flatten targets:", targets_flat.shape)

loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
print("Loss:", loss)

file_path = "the-verdict.txt"
with open(file_path, "r", encoding="utf-8") as f:
    text_data = f.read()

total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))
print("Total characters:", total_characters)
print("Total tokens:", total_tokens)

train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

from dataloader_v1 import create_dataloader_v1
torch.manual_seed(123)

train_loader = create_dataloader_v1(
    train_data,
    batch_size = 2,
    max_length = GPT_CONFIG_124M["context_length"],
    stride = GPT_CONFIG_124M["context_length"],
    drop_last = True,
    shuffle = True,
    num_workers = 0
)
val_loader = create_dataloader_v1(
    val_data,
    batch_size = 2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

print("Train loader:")
for x, y in train_loader:
    print(x.shape, y.shape)

print("Validation loader:")
for x, y in val_loader:
    print(x.shape, y.shape)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)

print("Train loss:", train_loss)
print("Validation loss:", val_loss)
