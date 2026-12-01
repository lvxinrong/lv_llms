import time

import tiktoken
import torch
from torch.utils.data import DataLoader

import device_mac_util
from calc_loss_util import calc_accuracy_loader, calc_accuracy_loss_loader
from classify_review_py import classify_review
from generate_text_util import generate_text_simple, text_to_token_ids, token_ids_to_text
from gpt2_load_util import load_pretrained_gpt
from spam_dataset import SpamDataset
from train_classifier_simple_py import train_classifier_simple
from train_model_simple_py import plot_values

tokenizer = tiktoken.get_encoding("gpt2")
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))

train_dataset = SpamDataset(
    csv_file='train.csv',
    max_length=None,
    tokenizer=tokenizer,
)
print(train_dataset.max_length)

val_dataset = SpamDataset(
    csv_file='validation.csv',
    max_length=train_dataset.max_length,
    tokenizer=tokenizer,
)

test_dataset = SpamDataset(
    csv_file='test.csv',
    max_length=train_dataset.max_length,
    tokenizer=tokenizer,
)

num_workers = 0
batch_size = 8
torch.manual_seed(123)

# drop_last=True 让 DataLoader 丢掉最后一个装不满的 batch，而不是把它当作一个小 batch 交出去。
# shuffle 只管第 1 步。False 时用 SequentialSampler，index 就是 0,1,2,3,...；True 时用 RandomSampler，先对整个 index 列表做一次随机排列，再按这个顺序切 batch。名字叫 shuffle，实际动的是 index 表。
# 为什么train_loader shuffle是True 而 val和test是false
# 训练的时候，样本需要打乱，不然模型会学习到样本的顺序。 验证和测试的时候，为了保证loss的一致，就严格按照顺序进行
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)

val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False)

test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False)


for input_batch, target_batch in train_loader:
    print("Input batch dimensions:", input_batch.shape)
    print("Target batch dimensions:", target_batch.shape)

print(f"{len(train_loader)} training batches")
print(f"{len(val_loader)} validation batches")
print(f"{len(test_loader)} test batches")

CHOOSE_MODEL = "gpt2-small (124M)"
INPUT_PROMPT = "Every effort moves"

BASE_CONFIG = {
    "vocab_size": 50257,     # Vocabulary size
    "context_length": 1024,  # Context length
    "drop_rate": 0.0,        # Dropout rate
    "qkv_bias": True         # Query-key-value bias
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
model = load_pretrained_gpt(BASE_CONFIG)
model.eval()

text1 = "Every effort moves you"
token_ids = generate_text_simple(
    model=model,
    idx = text_to_token_ids(text=text1, tokenizer=tokenizer),
    max_new_tokens=15,
    context_size=BASE_CONFIG["context_length"]
)
print(token_ids_to_text(token_ids=token_ids, tokenizer=tokenizer))


text_2 = (
    "Is the following text 'spam'? Answer with 'yes' or 'no':"
    " 'You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award.'"
)

token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(text_2, tokenizer),
    max_new_tokens=23,
    context_size=BASE_CONFIG["context_length"]
)

print(token_ids_to_text(token_ids, tokenizer))

for param in model.parameters():
    param.requires_grad = False

torch.manual_seed(123)
num_classes = 2

model.out_head = torch.nn.Linear(
    in_features=BASE_CONFIG["emb_dim"],
    out_features=num_classes
)

for param in model.trf_blocks[-1].parameters():
    param.requires_grad=True
for param in model.final_norm.parameters():
    param.requires_grad=True

inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
print("Inputs:", inputs)
print("Inputs.shape:", inputs.shape)

with torch.no_grad():
    outputs = model(inputs)

print("Outputs:", outputs)
print("Outputs.shape:", outputs.shape)

print("Last output token:", outputs[:, -1, :])

probas = torch.softmax(outputs[:, -1, :], dim=-1)
label = torch.argmax(probas)
print("Class Label:", label)

device = device_mac_util.get_mac_book_device()
model.to(device)

torch.manual_seed(123)

train_accuracy = calc_accuracy_loader(
    train_loader, model, device, num_batches=10
)
val_accuracy = calc_accuracy_loader(
    val_loader, model, device, num_batches=10
)
test_accuracy = calc_accuracy_loader(
    test_loader, model, device, num_batches=10
)

print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

with torch.no_grad():
    train_loss = calc_accuracy_loss_loader(
        train_loader, model, device, num_batches=5
    )
    val_loss = calc_accuracy_loss_loader(val_loader, model, device, num_batches=5)
    test_loss = calc_accuracy_loss_loader(test_loader, model, device, num_batches=5)

print(f"Training loss: {train_loss:.3f}")
print(f"Validation loss: {val_loss:.3f}")
print(f"Test loss: {test_loss:.3f}")

start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 5

train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs=num_epochs, eval_freq=50, eval_iter=5
)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))

plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)

epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))

plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="accuracy")

train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)
print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

torch.save(model.state_dict(), "review_classifier.pth")

text_1 = (
    "You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award."
)

print(classify_review(
    text_1, model, tokenizer, device, max_length=train_dataset.max_length
))

text_2 = (
    "Hey, just wanted to check if we're still on"
    " for dinner tonight? Let me know!"
)

print(classify_review(
    text_2, model, tokenizer, device, max_length=train_dataset.max_length
))