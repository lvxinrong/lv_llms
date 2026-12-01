GPT_CONFIG_124M = {
    "vocab_size": 50257, # BPE分词器使用的由50257个单词组成的词汇表
    "context_length": 1024, # 模型通过位置嵌入能够处理的最大输入词元数量
    "emb_dim": 768, # 嵌入的维度大小，可以将每个词元转换成768维的向量
    "n_heads": 12, # 多头注意力机制中注意力头的数量
    "n_layers": 12, # 模型中 transform块数量
    "drop_rate": 0.1, # dropout的强度，0.1表示有10%的隐藏单元被随机丢弃
    "qkv_bias": False # 是否在多头注意力机制的线性层添加一个偏置向量，用于查询，键和值的计算。
}

model_configs = {
    "gpt2-small": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}