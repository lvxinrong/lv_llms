import torch

p = torch.arange(24).reshape(2, 3, 4).float()  # 假装 (2, 3, 词表4)
print(p)
print(p.shape)
t = torch.tensor([[3, 1, 2],
               [0, 2, 1]])

print(p[0, [0,1,2], t[0]].shape)    # 配对抽取
print(p[0][:, t[0]])          # 你以为的那种写法
print(p[0][:, t[0]].shape)