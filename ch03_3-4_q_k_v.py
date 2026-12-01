import torch

from self_attention_v1 import SelfAttention_v1
from self_attention_v2 import SelfAttention_v2

# 3.3 自注意力
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.85, 0.64],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step
)

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)

W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

query_2 = x_2 @ W_query # 1 * 3  @ 3 * 2  ->  1 * 2
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value


keys = inputs @ W_key   # 6 * 3  @ 3 * 2    6 * 2
values = inputs @ W_value
print("Keys.shape:", keys.shape)
print("Values.shape:", values.shape)

keys_2 = keys[1]
attn_score_22 = query_2.dot(keys_2)
print("attn_score_22:", attn_score_22)

attn_score_2 = query_2 @ keys.T
print("attn_score_2:", attn_score_2)

d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_score_2/ d_k ** 0.5, dim=-1)
print("attn_weights_2:", attn_weights_2)

context_vec_2 = attn_weights_2 @ values
print("context_vec_2", context_vec_2)

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print("sa_v1:", sa_v1(inputs))

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print("sa_v2:", sa_v2(inputs))