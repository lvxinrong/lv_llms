import torch

from self_attention_v2 import SelfAttention_v2

torch.manual_seed(789)


# 3.3 自注意力 6 * 3
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.85, 0.64],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step
)

d_in = inputs.shape[1] # 3
d_out = 2

sa_v2 = SelfAttention_v2(d_in, d_out)  # 3 * 2
queryies = sa_v2.W_query(inputs) # inputs @ w_q  6 * 3 @ 3 * 2 - > 6 * 2
print("queryies.shape:", queryies.shape)
keys = sa_v2.W_key(inputs)
values = sa_v2.W_value(inputs)
attn_scores = queryies @ keys.T  # 6 * 2 @ 2 * 6 -> 6 * 6
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1) # dim = -1  在这里的含义就是按行做归一化因为 attn_scores 是 6 * 6 的矩阵，每一行都是一个token的注意力分数。
print(attn_weights)

context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length, context_length))
print(mask_simple)

masked_simple = attn_weights * mask_simple
print(masked_simple)

rows_sums = masked_simple.sum(dim = -1, keepdim=True)
masked_simple_norm = masked_simple / rows_sums
print(masked_simple_norm)

mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
print(masked)
# dim 的含义
attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)

context_vec = attn_weights @ values
print(context_vec)

torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5)
example = torch.ones(6, 6)
print(example)
print(dropout(example))