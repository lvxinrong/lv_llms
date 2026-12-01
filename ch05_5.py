# import tiktoken
# import torch
#
# from device_mac_util import get_mac_book_device
# from generate_text_util import generate, text_to_token_ids, token_ids_to_text
# from gpt_config_124m import GPT_CONFIG_124M, model_configs
# from gpt_model import GPTModel
# import numpy as np
#
# from gpt_download import download_and_load_gpt2
# settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
# print("Settings:", settings)
# print("Parameter dictionary keys: ", params.keys())
#
# model_name = "gpt2-small"
# NEW_CONFIG = GPT_CONFIG_124M.copy()
# NEW_CONFIG.update(model_configs[model_name])
# NEW_CONFIG.update({"context_length": 1024})
# NEW_CONFIG.update({"qkv_bias": True})
#
# gpt = GPTModel(NEW_CONFIG)
# gpt.eval()
#
# def assign(left, right):
#     if left.shape != right.shape:
#         raise ValueError("Shape mismatch: Left {} vs Right{}".format(left.shape, right.shape))
#
#     return torch.nn.Parameter(torch.tensor(right))
#
# def load_weights_into_gpt(gpt: GPTModel, params):
#     gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
#     gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])
#
#     for b in range(len(params["blocks"])):
#         q_w, k_w, v_w = np.split(
#             (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
#         gpt.trf_blocks[b].att.W_query.weight = assign(
#             gpt.trf_blocks[b].att.W_query.weight, q_w.T)
#         gpt.trf_blocks[b].att.W_key.weight = assign(
#             gpt.trf_blocks[b].att.W_key.weight, k_w.T)
#         gpt.trf_blocks[b].att.W_value.weight = assign(
#             gpt.trf_blocks[b].att.W_value.weight, v_w.T)
#
#         q_b, k_b, v_b = np.split(
#             (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
#         gpt.trf_blocks[b].att.W_query.bias = assign(
#             gpt.trf_blocks[b].att.W_query.bias, q_b)
#         gpt.trf_blocks[b].att.W_key.bias = assign(
#             gpt.trf_blocks[b].att.W_key.bias, k_b)
#         gpt.trf_blocks[b].att.W_value.bias = assign(
#             gpt.trf_blocks[b].att.W_value.bias, v_b)
#
#         gpt.trf_blocks[b].att.out_proj.weight = assign(
#             gpt.trf_blocks[b].att.out_proj.weight,
#             params["blocks"][b]["attn"]["c_proj"]["w"].T)
#         gpt.trf_blocks[b].att.out_proj.bias = assign(
#             gpt.trf_blocks[b].att.out_proj.bias,
#             params["blocks"][b]["attn"]["c_proj"]["b"])
#
#         gpt.trf_blocks[b].ff.layers[0].weight = assign(
#             gpt.trf_blocks[b].ff.layers[0].weight,
#             params["blocks"][b]["mlp"]["c_fc"]["w"].T)
#         gpt.trf_blocks[b].ff.layers[0].bias = assign(
#             gpt.trf_blocks[b].ff.layers[0].bias,
#             params["blocks"][b]["mlp"]["c_fc"]["b"])
#         gpt.trf_blocks[b].ff.layers[2].weight = assign(
#             gpt.trf_blocks[b].ff.layers[2].weight,
#             params["blocks"][b]["mlp"]["c_proj"]["w"].T)
#         gpt.trf_blocks[b].ff.layers[2].bias = assign(
#             gpt.trf_blocks[b].ff.layers[2].bias,
#             params["blocks"][b]["mlp"]["c_proj"]["b"])
#
#         gpt.trf_blocks[b].norm1.scale = assign(
#             gpt.trf_blocks[b].norm1.scale,
#             params["blocks"][b]["ln_1"]["g"])
#         gpt.trf_blocks[b].norm1.shift = assign(
#             gpt.trf_blocks[b].norm1.shift,
#             params["blocks"][b]["ln_1"]["b"])
#         gpt.trf_blocks[b].norm2.scale = assign(
#             gpt.trf_blocks[b].norm2.scale,
#             params["blocks"][b]["ln_2"]["g"])
#         gpt.trf_blocks[b].norm2.shift = assign(
#             gpt.trf_blocks[b].norm2.shift,
#             params["blocks"][b]["ln_2"]["b"])
#
#     gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
#     gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
#     gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])
#
# tokenizer = tiktoken.get_encoding("gpt2")
# # device = get_mac_book_device()
# device = "cpu"
# load_weights_into_gpt(gpt, params)
# gpt.to(device)
#
# torch.manual_seed(123)
# token_ids = generate(
#     model=gpt,
#     idx = text_to_token_ids("Every effort moves you", tokenizer),
#     max_new_tokens = 25,
#     context_size = NEW_CONFIG["context_length"],
#     top_k = 50,
#     temperature = 1.5,
# )
# print("Output text:\n", token_ids_to_text(token_ids, tokenizer))