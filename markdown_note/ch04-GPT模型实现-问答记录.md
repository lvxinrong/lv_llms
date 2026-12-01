# 第四章 · 实现一个 GPT 模型来生成文本 —— 问答记录

> **对应书籍**：*Build a Large Language Model (From Scratch)* 第 4 章
> **记录范围**：`nn.Embedding` 的形状语义 → 广播规则 → `GPTModel.forward` 逐行拆解 → LayerNorm（4.2）→ FFN / GELU（4.3）
> **记录方式**：按「疑问 → 结论 → 踩过的坑」整理，保留出错和纠错的过程，因为坑本身比结论更值钱。

---

## 目录

- [0. 速查卡（先看这个）](#0-速查卡先看这个)
- [1. Embedding 与形状（4.1 之前）](#1-embedding-与形状41-之前)
- [2. 广播规则](#2-广播规则)
- [3. pos_emb 专题](#3-pos_emb-专题)
- [4. device 参数](#4-device-参数)
- [5. GPTModel.forward 逐行拆解](#5-gptmodelforward-逐行拆解)
- [6. 前向传播 ≠ 训练](#6-前向传播--训练)
- [7. LayerNorm（4.2）](#7-layernorm42)
- [8. FFN / GELU（4.3）](#8-ffn--gelu43)
- [9. 工程与环境细节](#9-工程与环境细节)
- [10. 残差连接与 TransformerBlock（4.4 / 4.5）](#10-残差连接与-transformerblock44--45)
- [11. 第四章收尾：实测数据与生成基线](#11-第四章收尾实测数据与生成基线)
- [12. 盲点清单](#12-盲点清单)
- [13. 待办清单](#13-待办清单)

---

## 0. 速查卡（先看这个）

### 0.1 两条形状规则（背这两条就够）

| 层 | 参数形状 | 输出形状 |
|---|---|---|
| `nn.Embedding(n, d)` | `(n, d)` | **输入形状 + `(d,)`** |
| `nn.Linear(in, out)` | **`(out, in)`**（注意是反的） | **输入前几维 + `(out,)`** |

- `nn.Embedding` 的 `n`（行数）**不进输出形状**，只决定合法索引范围 `0 ~ n-1`
- `nn.Linear` **只在最后一维上运算**，前面的维原样保留

### 0.2 `GPTModel.forward` 形状轨迹

| 行 | 代码 | 形状 | 形状变了吗 |
|---|---|---|---|
| 2 | `in_idx` | `(B, T)` | — |
| 3 | `tok_embeds = self.tok_emb(in_idx)` | **`(B, T, 768)`** | ★ 加一维 |
| 4 | `pos_embeds = self.pos_emb(arange(seq_len))` | `(T, 768)` | 旁支（少 B 维） |
| 5 | `x = tok_embeds + pos_embeds` | `(B, T, 768)` | 不变（内容变了） |
| 6 | `x = self.drop_emb(x)` | `(B, T, 768)` | 不变 |
| 7 | `x = self.trf_blocks(x)` | `(B, T, 768)` | 不变 |
| 8 | `x = self.final_norm(x)` | `(B, T, 768)` | 不变 |
| 9 | `logits = self.out_head(x)` | **`(B, T, 50257)`** | ★ 换最后一维 |

**主干路径只变过两次形状**：第 3 行（加一维）、第 9 行（换最后一维）。中间全是**内容变换**。

### 0.3 全模型「参数 vs 输出」总表

| 层 | 参数形状 | 输入 | 输出 |
|---|---|---|---|
| `tok_emb`（Embedding） | `(50257, 768)` | `(B, T)` | `(B, T, 768)` |
| `pos_emb`（Embedding） | `(1024, 768)` | `(T,)` | `(T, 768)` |
| `W_query/W_key/W_value` | `(768, 768)` | `(B,T,768)` | `(B,T,768)` |
| `out_proj` | `(768, 768)` | `(B,T,768)` | `(B,T,768)` |
| FFN 第 1 层 | `(3072, 768)` | `(B,T,768)` | `(B,T,3072)` |
| FFN 第 2 层 | `(768, 3072)` | `(B,T,3072)` | `(B,T,768)` |
| LayerNorm | `(768,)` ×2 | `(B,T,768)` | `(B,T,768)` |
| **`out_head`（Linear）** | **`(50257, 768)`** | `(B,T,768)` | **`(B,T,50257)`** |

> **参数的形状几乎从来不是输出的形状。** 推形状永远从**输入**出发。

### 0.4 记号对照

| 含义 | 本书 | GPT-2 原生 / 论文 |
|---|---|---|
| 批次大小 | `batch_size` / B | `batch` |
| 序列长度 | `seq_len` / T | `n_tokens` / context length |
| 向量宽度 | `emb_dim` / C | `n_embd` / `d_model` |

### 0.5 配置（`GPT_CONFIG_124M`）

```python
{
    "vocab_size": 50257,      # tok_emb 行数
    "context_length": 1024,   # pos_emb 行数 = 单条序列长度上限
    "emb_dim": 768,           # 向量宽度 C
    "n_heads": 12,            # 每个注意力模块内部切 12 个头（宽度方向）
    "n_layers": 12,           # TransformerBlock 堆 12 层（深度方向）
    "drop_rate": 0.1,
    "qkv_bias": False,
}
```

---

## 1. Embedding 与形状（4.1 之前）

### Q1. `self.tok_emb(in_idx)` 是两个矩阵的点积吗（类似 `A @ B`）？

**不是。** 括号是 Python 的「调用对象」语法（`self.tok_emb(in_idx)` == `self.tok_emb.forward(in_idx)`），底层操作是**按行取数（gather / 索引）**。

```python
out = self.tok_emb(in_idx)
out = self.tok_emb.weight[in_idx]     # 完全等价：拿索引里的整数当行号去取整行
```

**一次乘法都没有，一次加法都没有**，纯粹是把那 768 个数从内存里搬出来。

**「等价于 one-hot @ W」这个说法半对：** 数学上 `one-hot(idx) @ W` 确实等于取行（因为 one-hot 里只有一个 1，乘法退化成挑选）。但实现上没人那么算——为了取一行去做 5 万次乘加纯属浪费。

- **one-hot @ W 是「它是什么」**（便于推导梯度）
- **gather 是「怎么算它」**（真实实现）

### Q2. `nn.Embedding` 这个「对象」到底是什么？

剥开看只有**一个东西**：

```python
emb = nn.Embedding(50257, 768)
emb.weight.shape          # (50257, 768)   ← 一个 nn.Parameter
list(emb.parameters())    # 列表里就这一个
emb.bias                  # AttributeError —— 根本没有
```

- `__init__`：创建一个 `(50257, 768)` 张量，用 `N(0, 1)` 填满，用 `nn.Parameter` 包起来注册
- `forward`：`F.embedding(idx, self.weight)`，也就是取行
- **没有激活函数，没有 bias，没有任何非线性**

**「embedding」这个名字讲的是「意图」，不是「算法」**：`embed` = 嵌入，指「把离散 ID 在 768 维连续空间里安一个位置」。操作层面它平凡到不能再平凡，**真正的魔力在 weight 里那 3800 万个数字上**。

**和 one-hot 的对比**：

| | one-hot | nn.Embedding |
|---|---|---|
| 形状 | `(50257,)` 稀疏 | `(768,)` 稠密 |
| 哪来 | 手写规则，固定 | **参数，反向传播学出来** |
| 相似度 | 任意两个 token 夹角都 90° | 可以表达「猫和狗比较像」 |
| 参数 | 0 | 38.6M |

> **更准确的说法：one-hot 是 Embedding 的「固定、不可学」退化版。**

**十行手写复刻**（证明没有魔法）：

```python
class MyEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)          # 和 nn.Embedding 默认初始化一致
    def forward(self, idx):
        return self.weight[idx]               # 唯一的操作
```

**关键：`self.weight = nn.Parameter(...)` 这一句是它能工作的前提。** `nn.Module` 重写了 `__setattr__`，发现赋的是 `Parameter` 就自动登记到 `parameters()` 里——这就是为什么 `.to(device)`、`optimizer`、`state_dict()` 都能找到它。如果直接 `self.weight = torch.empty(...)`（不包 `Parameter`），它就只是个普通属性，**不会被训练**。

### Q3. 输出形状到底是什么？

> **输出形状 = 输入（索引）的形状 + `(emb_dim,)`**

```python
emb = nn.Embedding(100, 8)                 # 表是 (100, 8)

emb(torch.tensor([3])).shape              # (1, 8)      取 1 行
emb(torch.tensor([3, 5])).shape           # (2, 8)      取 2 行
emb(torch.tensor([[3,5],[7,9]])).shape    # (2, 2, 8)   取 4 行，按 2×2 排
```

盯第三个：**表是 `(100, 8)`，输出是 `(2, 2, 8)`——`100` 从头到尾没在输出里出现过。**

**类比：图书馆**

```
图书馆 (weight):  50257 本书，每本 768 页      ← 参数，固定
借书单 (in_idx):  B × T 个书号                 ← 数据，运行时确定
借出的书 (输出):  B × T 本，每本还是 768 页     ← 激活值
```

**图书馆里有 5 万本书，不代表你借出 5 万本。**

**自检习惯**：看到 `xxx_emb(y)`，先问「**这次要取几个？**」答案就是 `y` 里的元素个数。

**另一条等价规则**：`nn.Embedding` 的**输出维数 = 输入维数 + 1**。

### Q4. ⚠️ 踩坑记录：两次把「参数形状」当成「输出形状」

| 错误想法 | 实际 |
|---|---|
| `tok + pos` 的形状是 `(50257, 768)` | 是 `(B, T, 768)`；`(50257,768)` 是 `tok_emb.weight` |
| `self.pos_emb(arange(T))` 是 `(1024, 768, 768)` | 是 `(T, 768)`；`(1024,768)` 是 `pos_emb.weight` |
| `self.out_head(x)` 输出 `(50257, 768)` | 是 `(B, T, 50257)`；`(50257,768)` 是 `out_head.weight` |

**判断方法：这个张量的数值从哪来？**

- 来自**另一张表**（`weight`、`scale`、`shift`）→ **参数**
- 来自**前一层算出来的** → **激活值**

**反面证据**：如果 `tok_emb` 真是 `(50257,768)`，那第 5 行 `tok_embeds + pos_embeds` 立刻报错——

```
tok_embeds: (50257, 768)
pos_embeds: (     4, 768)
                  └── 50257 vs 4 → 都不是 1 也不相等 → 报错
```

**代码能跑起来这件事本身，就证明了它不是那个形状。**

---

## 2. 广播规则

### Q5. 广播的完整规则

**三步算法**：

1. **右对齐**——从最后一维开始往前比（**最重要的一条，永远别从左往右看**）
2. **左边补长度 1 的轴**——维度少的补到维度数相同（**只在轴数不同时才发生**）
3. **逐维检查**：相等 → 过；有一个是 1 → 该维拉伸；都不是 1 又不相等 → **报错**

结果形状 = 每一维取**那个不是 1 的值**（不是取 max，见下方修正）。

**判定表**：

| A 该维 | B 该维 | 结果 | 说明 |
|---|---|---|---|
| 4 | 4 | 4 | 相等 |
| 4 | 1 | 4 | B 扩 4 份 |
| 1 | 4 | 4 | A 扩 4 份 |
| 1 | 1 | 1 | 都只有一份 |
| 4 | 2 | ❌ | 非 1 且不等 |
| **0** | **1** | **0** | 1 是通配符，但 0 **不是** |
| **0** | **4** | ❌ | 0 也不是通配符 |

**⚠️ 修正**：结果维不是「取 max」，而是「**取那个不是 1 的值**」。因为存在长度为 0 的轴这种边缘情形，`max(0,1)=1` 是错的。实测：`numpy.broadcast_shapes((3,0),(1,1))` → `(3,0)`。

**伪代码**：

```python
def can_broadcast(sa, sb):
    for a, b in zip(reversed(sa), reversed(sb)):     # 右对齐
        if a != b and a != 1 and b != 1:
            return False                             # 有一维不合格就整体失败
    return True
```

### Q6. 「前一个广播后一个」这个说法不对

**广播是对称的、联合判定的**，两边都可能被扩：

```python
(3, 1, 4) + (1, 2, 1)
#   ↑        ↑
# 两边同时扩：
#    dim0: 3 vs 1 → B 扩成 3
#    dim1: 1 vs 2 → A 扩成 2
#    dim2: 4 vs 1 → B 扩成 4
# → (3, 2, 4)
```

所以别说「前一个扩后一个」，说「**形状里的 1 被扩**」。

### Q7. 「左边补 1」补的是**轴**，不是数字

`(2, 1)` 补成 `(1, 2, 1)`：**数据一个没多、一个没少**，只是形状描述里多了一个「长度为 1 的轴」。更准确的说法是「**在最左边增加长度 1 的轴**」。

`(1,2,1)` 里的两个 1 来源不同：

```
(2, 1)  →  (1, 2, 1)
            ↑  ↑  ↑
            │  │  └─ 原本就有（跟对方的 4 配对）
            │  └──── 原本就有（值 2）
            └─────── 左补出来的（跟「对方多出来的前导维」配对）
```

**什么时候才真的补？只在轴数不同时**：

```python
(3, 1, 4) + (2, 1)        # B 2 维 → 补成 (1,2,1) → (3,2,4)
(3, 1, 4) + (4,)          # B 1 维 → 补成 (1,1,4) → (3,1,4)
(3, 1, 4) + (2, 3, 1, 4)  # A 反而要补 → A 补成 (1,3,1,4) → (2,3,1,4)
```

**注意最后一行：补 1 不一定补在右边那个身上，谁的轴少就补谁。**

### Q8. ⚠️ 「先补轴再比较」和「先对齐再比较」结果一样

`(3,1,4) + (2,1)` 的两种走法：

```
走法一：先补轴
   B: (2,1) → (1,2,1)
   比较: dim0: 3 vs 1 → 3  (B 扩 3 份)
         dim1: 1 vs 2 → 2  (A 扩 2 份)
         dim2: 4 vs 1 → 4  (B 扩 4 份)
   结果: (3, 2, 4)

走法二：先右对齐，不补
   B: (   2, 1)  ← 贴最右边
   比较: dim0: 3 vs (缺) → 3   (缺 = 隐含的 1)
         dim1: 1 vs 2    → 2
         dim2: 4 vs 1    → 4
   结果: (3, 2, 4)
```

**逐步比较的内容完全一致。** 原因：左补的那些 1 永远只会撞上「对方法本来就多出来的前导维」，而那些维的结论本来就是「取对方的尺寸」。

**补轴那一步的意义只是记账**——把「缺失」显式化成一个 1，让你一眼看出「它在 dim0 上是要共享的」。**它是一个视角，不是一次运算。**

### Q9. 加减乘除都行吗？

**广播不是运算符的功能，而是一层「形状兼容检查」**。凡是**逐元素算子**都遵守。

| 类别 | 例子 | 广播？ |
|---|---|---|
| **逐元素（pointwise）** | `+ - * / // % **`、`abs` `exp` `log` `sqrt` `clamp` `maximum` `where`、比较、逻辑 | ✅ 完整遵守 |
| **归约（reduction）** | `sum` `mean` `max` `std` `argmax` | ❌ 没有广播；靠 `dim=` / `keepdim=True` |
| **矩阵乘（matmul）** | `@` `torch.matmul` `torch.bmm` | ⚠️ **另一套**：batch 维广播，**最后两维不广播** |

**逐元素算子里，语义差别值得记**：

| 算子 | 广播 `(D,)` 到 `(B,T,D)` 时的含义 |
|---|---|
| `+` / `-` | 每个特征维一个**偏置** |
| `*` / `/` | 每个特征维一个**缩放因子** |

**归约的搭档是 `keepdim=True`**：

```python
x = torch.randn(2, 3, 4)
x.sum(dim=-1).shape                    # (2, 3)
x.sum(dim=-1, keepdim=True).shape      # (2, 3, 1)  ← 保留成 1，方便接着广播
```

**`@` 的规则**：

```python
(B, T, D) @ (D, K)          → (B, T, K)     # 右操作数没 batch 维
(B, H, T, T) @ (T, D)       → (B, H, T, D)  # 一个矩阵被所有 batch 共用
(B, H, T, T) @ (1, 1, T, D) → (B, H, T, D)  # batch 维靠 1 广播
(3, 4) @ (3, 4)             → ❌ 4 vs 3，最后两维不广播
```

**对比同一个形状组合**：

```python
tok + pos       # (B,T,D) + (T,D) → (B,T,D)  逐元素，形状不变
x @ W           # (B,T,D) @ (D,K) → (B,T,K)  加权求和，末尾维被换掉
```

> **前者「不改形状」，后者「改形状」。**

**`*` ≠ `@`（最常见的 bug 来源）**：

```python
a = torch.randn(3, 4); c = torch.randn(4)
a * c     # ✅ (3,4)  每列乘一个数，逐元素
a @ c     # ✅ (3,)   矩阵乘向量，把 4 维压缩掉了
```

**两个常见的隐藏陷阱**：

1. **`(B,T,D) + (B,D)` 在 `T == B` 时会静默算错**——不报错、形状正确、语义全错。
2. **广播视图不能原地写**：`b.expand(3,4) += 1` 报 RuntimeError，先 `.clone()`。

### Q10. 多维广播看不懂？把它读成「一叠 2D」

```
(2, 3, 4)    =  2 张 3×4 的纸，摞成一叠
(5, 2, 3, 4) =  5 摞、每摞 2 张 3×4 的纸
(B, H, T, T) =  B×H 张 T×T 的纸（每头一张注意力表）
```

**右对齐这个动作本质上是在切两段**：

```
(  2 ,  3 ,  4  )
    ↑    └──┬──┘
    │       └──── 重叠区 = 「形状」（纸内部长什么样）
    └──────────── 多出来的前导维 = 「份数」（有几张纸）
```

| 角色 | 判定方式 |
|---|---|
| **份数维**（多出来的） | 对方隐式为 1 → 永远合法，就是把纸复印几份 |
| **形状维**（对上的） | 逐维判 `相等 or 有 1` ← **这就是熟悉的 2D** |

**核心洞察：一旦「份数」对上了，剩下的比较完全退化成 2D。**

三个例子：

```python
(2,3,4) + (3,4)      # 份数 2v1 → 复印；形状 (3,4) 一致 → (2,3,4)
(2,3,4) + (2,3,1)    # 份数 2v2 相同；形状退化成 2D 的 (3,4)+(3,1) → (2,3,4)
(2,3,4) + (2,1,4)    # 份数 2v2 相同；形状退化成 2D 的 (3,4)+(1,4) → (2,3,4)
```

**拍扁法（把 3D 硬变成 2D）**：

```python
A = torch.randn(2, 3, 4); b = torch.randn(4)
x = A + b
y = (A.reshape(6, 4) + b).reshape(2, 3, 4)
torch.allclose(x, y)     # True
```

**为什么能拍？** 因为逐元素运算不跨位置，而 `reshape` 不改变数据的排列顺序。**前面那些维只是「份数」，拍扁之后份数变成了行数。**

**LLM 实战口诀**：

> 最左边那一两维（B、H）永远是「份数」，永远自动共享。读形状时可以直接遮住它们，只看右边尾巴。

```python
(B,T,D) + (T,D)      → 遮住 B → (T,D) + (T,D) ✅
(B,T,D) + (D,)       → 遮住 B → (T,D) + (D,)  ✅ 熟悉的 2D
(B,H,T,T) + (T,T)    → 遮住 B,H → (T,T) + (T,T) ✅
```

**自己验证**：

```python
torch.broadcast_shapes((3, 4), (4,))       # torch.Size([3, 4])
torch.broadcast_shapes((3, 4), (3, 1))     # torch.Size([3, 4])
torch.broadcast_shapes((3, 4), (3,))       # 报错
```

---

## 3. pos_emb 专题

### Q11. 为什么 `pos_emb` 是 `(context_length, emb_dim)`？

**先修正一个概念**：表里存的是「位置的样子」，不是「某个序列的位置信息」。

| | 是什么 | 什么时候确定 |
|---|---|---|
| **表（参数）** | 「位置 0 长什么样、位置 1 长什么样……」 | 训练时学出来，**对所有句子通用** |
| **索引（运行时）** | 「这次要用第 0~3 个位置」 | 由 `torch.arange(seq_len)` 现算，**不入表** |

**为什么行数是 `context_length`？**

| 表 | 行号是什么 | 行数 | 为什么是这个数 |
|---|---|---|---|
| `tok_emb` | 词 ID | `vocab_size` = 50257 | 最多有 5 万多个不同的词 |
| `pos_emb` | 位置 ID | `context_length` = 1024 | 最多看 1024 个位置 |

> **「上下文长度」这个配置的真实物理含义，就是位置表的行数。** 序列超过 1024 → 位置 1024 在表里没有对应行 → `IndexError`。

**为什么列数是 `emb_dim`？** 因为「表示位置」的东西不能是一个数，必须是向量：

**理由一（形状）**：要和 `tok_embeds` 相加，形状必须配得上。

```
候选 A: (T,)        每位置 1 个数 → (B,T,D) + (T,) → 右对齐 D vs T → ❌ 报错
候选 B: (T,1)       形状能跑 ✅，但语义是「位置 t 给所有 768 个通道加同一个标量 s_t」
候选 C: (T,D)       ← GPT-2 的选择
```

**理由二（硬性）：候选 B 会被 LayerNorm 彻底抹掉。**

LayerNorm 在最后一维（768）上做归一化。假设位置只贡献一个标量 $s_t$，即 $x'_{t,d} = x_{t,d} + s_t$，那么：

$$\text{mean}_d(x') = \text{mean}_d(x) + s_t$$
$$x'_{t,d} - \text{mean}_d(x') = (x_{t,d} + s_t) - (\text{mean}_d(x) + s_t) = x_{t,d} - \text{mean}_d(x)$$

**$s_t$ 被完全约掉了。** 而 TransformerBlock 的第一个操作就是 LayerNorm，所以这个位置信号**进了第一层就归零**。

> **位置向量必须在通道维上「有花样」，才能活过 LayerNorm。**

**理由三（表达力）**：1 个自由度只能表达「靠前/靠后」的强弱；768 个自由度可以学出「位置 0 特殊」「首尾有别」「某种周期性」等任意结构。而且 attention 计算的是 $Q \cdot K$ 点积，**（相对）位置关系要通过向量的内积来表达**。

**运行时到底发生什么**：

```python
seq_len = 4
pos_ids = torch.arange(seq_len)            # (4,)       ← 一维
pos_embeds = self.pos_emb(pos_ids)         # (4, 768)   ← 两维
```

**形状差异精确对应语义差异**：

| | 输入 | 输出 | 带不带 B |
|---|---|---|---|
| `tok_emb` | `(B, T)` | `(B, T, D)` | **带** —— 「哪个词」和**具体哪句话**有关 |
| `pos_emb` | `(T,)` | `(T, D)` | **不带** —— 「第几位」和**哪句话无关** |

> **B 维的有无，就是「这件事是否随样本变化」的记号。** 也正因为不带 B，它才能靠广播加给所有样本。

### Q12. `context_length = 1024` 是「一个批次最多 1024 个词元」吗？

**不是。是「每条序列」的上限，与 batch 无关。**

```
in_idx: (B, T)
约束是:  T ≤ 1024        ← 只管 T，不管 B
整批总词元数 = B × T     ← 可以远超 1024

例: B = 8, T = 1024  →  一批 8192 个 token，完全合法
```

| 名称 | 符号 | 受 1024 限制吗 |
|---|---|---|
| 序列长度 / 上下文长度 | `T` | ✅ **受** |
| 批大小 | `B` | ❌ 不受 |
| 整批词元数 | `B × T` | ❌ 不受 |

**三条理由说明 1024 这个硬限制从哪来**：

1. **位置表只有 1024 行** —— `pos_emb(arange(1025))` → `IndexError`
2. **注意力是 $O(T^2)$** —— `(B,H,T,T)`，T 翻倍则 4 倍
3. **掩码是 `(T,T)`**

**顺带澄清**：位置 ID **不是数据给的，是程序算的**（`torch.arange`）。数据集只提供 token ID。

**1024 个 token 大约是多少内容**：

| 内容 | 量级 |
|---|---|
| 英文 | 约 750~800 个单词（1 token ≈ 4 字符） |
| 中文（GPT-2 分词器） | 少得多——字节级 BPE，一个汉字（UTF-8 3 字节）常要 2~3 个 token |

实测：

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
print(len(enc.encode("床前明月光，疑是地上霜。")))   # 明显多于同长度的英文
```

### Q13. 序列长度不够 1024 会怎样？

**完全没问题，`T` 本来就是个变量**——模型从 `in_idx.shape` 读它，不假设是 1024。

**两种场景下「不够长」含义完全不同**：

**场景 A：滑动窗口切片（书第二章 / 第五章）**

```python
for i in range(0, len(token_ids) - max_length, stride):
    input_chunk = token_ids[i : i + max_length]
```

**根本不会出现「不够长」**——窗口是等宽的，末尾凑不满的片段直接被循环上界丢掉，**每条样本恰好 `max_length` 个 token**，连 padding 都不需要。

**场景 B：真实变长数据（书第六章邮件分类）** → 必须 **padding 到批内最长**，并配：

1. **注意力掩码**：不能让真实 token 去注意填充位
2. **loss 的 `ignore_index=-100`**：填充位的 loss 不计入

**真正的代价：训练时 `T` 太短，位置表后面的行「不活」**

```python
# 训练全程 T = 4
# → 位置表只有第 0~3 行被训练
# → 第 4~1023 行一直停在 N(0,1) 随机初始化值
# → 推理用 T = 500 时，位置 4~499 是从未训练的随机向量 → 质量断崖
```

**好处**：`T` 短便宜得多（注意力 $O(T^2)$，显存随 $B×T^2$ 增长）。

**实践准则：训练和推理的 `T` 分布尽量一致**（匹配，不是大小）。训练 `T=4` + 推理 `T=4` 完全健康；训练 `T=4` + 推理 `T=500` 才是灾难。

### Q14. `pos_emb` 在整个训练过程中会被反复更新吗？是同一份还是每批一份？

**只有一份，从头到尾都是同一份。** 这里有个关键区别：

| | 生命周期 | 每批一样吗 |
|---|---|---|
| **梯度** `weight.grad` | 每批算一份，`zero_grad()` 后清空 | ❌ 每批不同，用完即弃 |
| **参数** `weight` | 全程**只有一份** | ✅ 同一份、同一块内存 |

**参数是「一份共享的存储」，梯度是「这一批对它的修改意见」。**

**一个 batch 里的四步**：

```python
pos_embeds = self.pos_emb(arange(T))   # ① 只读：取出前 T 行，不改动任何东西
loss = ...
loss.backward()                        # ② 反向：梯度累加到 weight.grad 的前 T 行
optimizer.step()                       # ③ 用 grad 原地更新 weight
optimizer.zero_grad()                  # ④ 清零 grad
```

**关键**：`forward` 是完全只读的。查表不改表。位置表变，只可能因为第 ③ 步。

**跨 batch、跨 epoch 都是同一份、同一块内存**（优化器的更新是原地做的 `p.data.add_(...)`）。**随机初始化只发生在 `__init__` 那一瞬间。**

**验证**：

```python
w = model.pos_emb.weight
ptr_before = w.data_ptr()
snap = w.detach().clone()

loss = model(torch.randint(0, 100, (2, 4))).mean()
loss.backward(); opt.step()

print(w.data_ptr() == ptr_before)          # True  还是同一块内存
print(torch.equal(snap, w))                # False 内容变了
print(torch.equal(snap[:4], w[:4]))        # False 前 4 行变了（T=4）
print(torch.equal(snap[4:], w[4:]))        # True  T=4 之后的行完全没动
```

**反证：如果每批一份新的表，就彻底学不到了。** 一份参数的全部价值，就在于它是「整个数据集的规律被压缩进的一份共享存储」。

**什么时候真的不是同一份**：

| 情况 | 同一份？ |
|---|---|
| 第 2 个 batch / 第 3 个 epoch | ✅ |
| `GPTModel(cfg)` 重新构造 | ❌ 全新随机表 |
| `load_state_dict(...)` | ❌ 内容被覆盖 |
| `model.pos_emb = nn.Embedding(...)` | ❌ 换新对象（且会脱离优化器） |
| 多卡 DDP | ⚠️ 每卡一份副本，靠 all-reduce 同步 → 效果等价于一份 |
| 梯度累积（N 批才 step） | ✅ 同一份，只是梯度先累加 |

### Q15. 同一个 token 在不同序列中位置不同，会反复更新 `pos_emb` 吗？

**先钉死一件事：`pos_emb` 只按「位置」索引，永远不按 token 索引。**

```python
pos_embeds = self.pos_emb(torch.arange(seq_len))   # 输入里没有 token ID
```

**同一个 token 在不同位置 → 两件互不干扰的事**：

```
序列: [4, 7, 4]

  (tok=4, pos=0)  →  更新 tok_emb 第 4 行  +  pos_emb 第 0 行
  (tok=7, pos=1)  →  更新 tok_emb 第 7 行  +  pos_emb 第 1 行
  (tok=4, pos=2)  →  更新 tok_emb 第 4 行  +  pos_emb 第 2 行
                     └────┬────┘            └────┬────┘
                   token 4 出现两次，        pos_emb 三行各更新一次
                   梯度累加两次
```

**`tok_emb` 和 `pos_emb` 是两根独立的轴**——一根按「你是谁」索引，一根按「你在哪」索引。

**核心问题：位置 0 在不同句子里内容千差万别，`pos_emb[0]` 学到的到底是什么？**

**答案：不会学乱，因为更新是「累加求平均」，不是「覆盖」。**

$$\Delta W_{pos}[t] = -\eta \cdot \frac{1}{|\mathcal{B}|}\sum_{b \in \mathcal{B}} \nabla_{W_{pos}[t]} \ell_b$$

- **共同的、系统性的成分** → 各样本方向一致，**叠加放大**，被学下来
- **个别 token 带来的噪声** → 各样本方向随机，**互相抵消**，被平均掉

> **留下的不是「位置 0 是什么词」，而是「位置 0 这个位置本身，应该带来什么样的系统偏移」。**

**类比：座位 vs 坐的人**

| | 类比 | 学到什么 |
|---|---|---|
| `tok_emb` | **坐的人** | 这个人是谁（词的内容） |
| `pos_emb` | **座位**（第一排靠窗） | 这个位置有什么属性 |

教室里「第一排」这个座位，今天坐张三、明天坐李四，但**「第一排」的属性是稳定的**。

**分工**：

| 需求 | 谁负责 |
|---|---|
| 「所有序列的第 0 位，都该这样偏移」 | **`pos_emb`**（无条件，一行一个向量） |
| 「如果第 0 位是某个特定词，才特殊处理」 | **attention / FFN**（有条件，看内容） |

**确认：同一个 token 在不同位置，最终表示确实不同**

```python
in_idx = torch.tensor([[4, 4]])
tok = model.tok_emb(in_idx)              # (1, 2, 768)
pos = model.pos_emb(torch.arange(2))     # (2, 768)
x = tok + pos

x[0, 0].equal(x[0, 1])       # False ← 同一个词，两个位置，表示不同 ✅
tok[0, 0].equal(tok[0, 1])   # True  ← 词向量本身相同
```

**差异完全来自 `pos`。**

---

## 4. device 参数

### Q16. `device=...` 是什么意思？

**含义：这块张量住在哪。**

| 设备字符串 | 是什么 |
|---|---|
| `"cpu"` | CPU 内存（默认） |
| `"cuda"` / `"cuda:0"` | 第 0 号 NVIDIA GPU 显存 |
| `"mps"` | Apple Silicon 的 GPU |

**PyTorch 有一条硬规则：参与同一次运算的所有张量必须在同一个设备上。**

```
RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu!
```

为什么不自动帮你搬？因为 CPU 内存和 GPU 显存是两块物理上分开的存储，之间要靠 PCIe 拷贝——慢且昂贵。所以它选择**明确报错**。

**`device=` 和 `.device` 是两回事**：

| 写法 | 方向 | 含义 |
|---|---|---|
| `xxx.device` | **读** | 这个张量现在住在哪 |
| `func(..., device=xxx.device)` | **写** | 新建张量时指定住哪 |

**`nn.Module` 本身没有 `.device`**：

```python
tok_embeds.device                        # 张量 ✅
self.tok_emb.weight.device               # 参数张量 ✅
next(self.parameters()).device           # ✅
self.tok_emb.device                      # ❌ AttributeError（模块没有）
```

**三个写法细节**：

1. **直接创建 vs 先建后搬**：`torch.arange(T, device=d)` ✅ 零拷贝；`torch.arange(T).to(d)` ⚠️ 多一次拷贝
2. **`.to()` 对张量和模块行为不同**：
   ```python
   model.to("cuda")        # 原地修改模块参数，返回 self
   x = x.to("cuda")        # 张量默认返回【新张量】，必须接返回值！
   x.to("cuda")            # ❌ 这行什么也没发生
   ```
3. **标准写法**：
   ```python
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   ```

### Q17. 为什么整个 forward 里只有 `pos_emb` 那一行指定了 `device`？

**核心规则**：

> **只有「无中生有」创建张量的地方才需要指定 `device`；凡是「由已有张量算出来」的，设备会自动继承。**

**把 forward 的设备来源列出来**：

```python
def forward(self, in_idx):                      # in_idx: 调用方给的，自带 device
    tok_embeds = self.tok_emb(in_idx)           # ✅ 继承 in_idx
    pos_embeds = self.pos_emb(
        torch.arange(seq_len, device=in_idx.device)   # ★ 唯一「凭空创建」
    )
    x = tok_embeds + pos_embeds                 # ✅ 继承
    x = self.drop_emb(x)                        # ✅ 继承
    x = self.trf_blocks(x)                      # ✅ 继承
    x = self.final_norm(x)                      # ✅ 继承
    logits = self.out_head(x)                   # ✅ 继承
```

`torch.arange(seq_len)` 的输入**只有长度和步长，全是 Python 数字**——没有任何张量给它继承设备。

**但模型里还有另一个「凭空造张量」的地方：第三章的注意力掩码**

```python
self.register_buffer(
    "mask",
    torch.triu(torch.ones(context_length, context_length), diagonal=1)
)
```

**同样是「凭空造张量」，为什么两种处理方式？**

| | `mask` | `torch.arange(seq_len)` |
|---|---|---|
| 形状依赖什么 | `context_length`（**构造时已知**） | `seq_len`（**运行时才知道**） |
| 内容 | 恒定，和输入无关 | 每次都是新的 |
| 造几次 | **一次**（`__init__` 里） | 每次 forward |
| 处理方式 | **`register_buffer`** | **`device=`** |

**判断标准：这个张量的形状和内容能不能在构造时确定？** 能 → buffer；不能 → 运行时造 + 显式 device。

**`register_buffer` 的额外好处**：

```python
model.state_dict()      # ✅ 会包含 mask
model.to("cuda")        # ✅ 会被搬过去
model.parameters()      # ❌ 不在里面 → 优化器不会更新它
```

**「跟着模型走，但不参与训练」——这就是 buffer 的定义。**

**LLM 代码里所有需要留心设备的点**：

| 代码 | 用途 | 处理 |
|---|---|---|
| `torch.arange(seq_len)` | 位置 ID | 显式 `device=` |
| `torch.triu(torch.ones(...))` | 因果掩码 | `register_buffer` |
| `torch.zeros(...)` | KV cache | 显式 `device=` |
| `torch.tensor([...])` | 手写索引 | 显式 `device=` |
| `F.cross_entropy(...)` | 损失 | ✅ 自动继承 |

**这就是「设备对齐只需要管两头」的原因**：

```
① 数据搬运:  x = x.to(device)      ← dataloader 出来时
② 模型搬运:  model.to(device)      ← 训练开始前
③ 中间:      全自动，除了上面那几处「造张量」
```

---

## 5. GPTModel.forward 逐行拆解

```python
def forward(self, in_idx):
    batch_size, seq_len = in_idx.shape
    tok_embeds = self.tok_emb(in_idx)
    pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
    x = tok_embeds + pos_embeds
    x = self.drop_emb(x)
    x = self.trf_blocks(x)
    x = self.final_norm(x)
    logits = self.out_head(x)
    return logits
```

### Q18. 第 2 行：`batch_size, seq_len`

**`in_idx` 是 `(B, T)` 两维，没有 C。** C 是第 3 行查表之后才出现的。

| 张量 | 形状 | 有 C 吗 |
|---|---|---|
| `in_idx`（输入） | `(B, T)` | ❌ |
| `tok_embeds` | `(B, T, C)` | ✅ **C 从这一行诞生** |

**注意**：`batch_size` 赋值了但这一版**从没用过**。所以整个 forward 里 **B 维从头到尾没有被任何操作混合过**。

### Q19. 第 3 行：`tok_embeds` 是 `(B, T, 768)`

**形状的来历**：`(B, T)` + `(emb_dim,)` = `(B, T, 768)`
- 左边两维**继承输入**（所以能处理任意 T）
- 右边一维**由表决定**

**逐元素对应关系**：

```python
tok_embeds[b, t, :] == self.tok_emb.weight[in_idx[b, t], :]
```

**参数量级对比**：

| | 元素个数 | 内存 |
|---|---|---|
| 参数 `weight` | 50257 × 768 = **38.6M** | 约 154 MB |
| 激活 `tok_embeds`（B=2,T=4） | 6144 | 约 24 KB |
| 激活 `tok_embeds`（B=8,T=1024） | 6.29M | 约 25 MB |

### Q20. 第 4 行：`pos_embeds` 是 `(T, 768)`

```
索引 torch.arange(seq_len) → (T,) 一维 → 输出 (T, 768) 二维
```

**表是 `(1024, 768)`，进输出形状的只有 `768`；`1024` 只决定合法位置范围 0~1023。**

**⚠️ 形状撞车的陷阱**：当 `T = 1024` 时，`pos_embeds` 的形状**看起来和表一样**，但它们是两个完全不同的东西：

| | `self.pos_emb.weight` | `pos_embeds` |
|---|---|---|
| 是什么 | **参数**（可训练） | **激活值**（中间结果） |
| 形状 | `(1024, 768)` 永远 | `(T, 768)` 随 T 变 |
| 谁改它 | 优化器 | 查表产生，只读 |

**两条 embedding 的并排对比**：

| | `tok_embeds` | `pos_embeds` |
|---|---|---|
| 表（参数） | `(50257, 768)` | `(1024, 768)` |
| 表的行数由谁定 | `vocab_size` | `context_length` |
| 索引是什么 | `in_idx` | `torch.arange(T)` |
| **索引从哪来** | **数据（数据集给的）** | **程序生成的** |
| 索引形状 | `(B, T)` | `(T,)` |
| **输出形状** | **`(B, T, 768)`** | **`(T, 768)`** |
| 有 B 维吗 | ✅ | ❌ |
| 行号含义 | 你是哪个词 | 你在第几位 |

### Q21. 第 5 行：`x = tok_embeds + pos_embeds`

```
tok_embeds:  (B, T, 768)
pos_embeds:       (T, 768)      ← 右对齐，左补 1 → (1, T, 768)
             ─────────────────
dim0: B vs 1     → 扩到 B
dim1: T vs T     → 相等
dim2: 768 vs 768 → 相等
结果:        (B, T, 768)
```

**语义**：位置 `t` 的向量被加到**所有 B 个样本**在第 `t` 位上。**「共享」在形状上的表达就是那个 1。**

**这一步是位置信息真正「生效」的时刻**：

```python
in_idx = torch.tensor([[4, 4]])
tok = emb(in_idx)
pos = pos_emb(torch.arange(2))

tok[0, 0].equal(tok[0, 1])                   # True  ← 查表结果一样
(tok + pos)[0, 0].equal((tok + pos)[0, 1])   # False ← 加位置后不一样了 ✅
```

**这一行也是整个 forward 里最后一次「显式」的位置信息**：

```
tok_embeds ┐
           ├─ + pos_embeds  ← 位置信息在这里被「烧进」x 的内容里
pos_embeds ┘
              ↓
        drop_emb / trf_blocks / final_norm / out_head
        ↑ 这些层里，没有任何一层再显式地知道「这是第几位」
```

**位置信息从此溶解在 768 个通道的数值里**，靠 `x` 的内容往下携带。这也解释了为什么那 768 维向量必须「通道间有差异」——**它承担了全部的位置表达能力**。

**⚠️ 形状没变，所以形状不能当证据**：`x` 和 `tok_embeds` 形状完全相同，从形状上看不出「加没加位置」。

### Q22. 第 6 行：`x = self.drop_emb(x)` —— ❌ 这**不是**因果掩码！

**`self.drop_emb` 是 Dropout**：

```python
self.drop_emb = nn.Dropout(cfg["drop_rate"])      # 0.1
```

**因果掩码根本不在 `GPTModel.forward` 这一层**，它藏在注意力模块内部：

```
GPTModel.forward
 ├─ tok_emb / pos_emb
 ├─ drop_emb(x)                  ← dropout
 └─ trf_blocks(x)                # nn.Sequential(TransformerBlock × 12)
      └─ TransformerBlock.forward
           └─ self.att(x)         # MultiHeadAttention ★ 掩码在这里面
```

**真正的掩码代码**（第三章 `MultiHeadAttention.forward`）：

```python
attn_scores = queries @ keys.transpose(2, 3)            # (b, h, T, T)
mask_bool = self.mask.bool()[:num_tokens, :num_tokens]  # (T, T) 上三角
attn_scores.masked_fill_(mask_bool, -torch.inf)         # ★★ 因果掩码（softmax 之前）
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
attn_weights = self.dropout(attn_weights)               # 这里也有 dropout，也不是掩码
```

**对照表**：

| | `drop_emb`（Dropout） | 因果掩码 |
|---|---|---|
| 代码位置 | `GPTModel.forward` | `MultiHeadAttention.forward` |
| 作用对象 | **单个元素** `(b,t,d)`，各自独立 | 分数矩阵 `(b,h,T,T)` 的**右上三角** |
| 屏蔽什么 | **随机**挑元素置 0 | **固定**屏蔽「未来的位置」 |
| 随机吗 | ✅ 每次不同 | ❌ 完全确定 |
| `train`/`eval` 有别吗 | ✅ `eval` 时关闭 | ❌ 两种模式一样 |
| 屏蔽后怎么处理 | 保留项除以 `1-p` | 填 `-inf` → softmax 后变 0 |
| 目的 | **正则化，防过拟合** | **防止答案泄露**，保证任务有意义 |

**两个一句话分辨法**：

1. **屏蔽的位置是随机的还是固定的？** 随机 → Dropout；固定右上三角 → 因果掩码
2. **它需要知道 T 和 T 的关系吗？** 不需要（逐元素独立）→ Dropout；需要（T×T 三角矩阵）→ 掩码

**书里的命名规律**：

- 凡是名字带 **`drop`** 的 → Dropout：`drop_emb`、`drop_shortcut`、`att` 里的 `self.dropout`
- 凡是名字带 **`mask`** 的 → 因果掩码：`self.mask`、`mask_bool`、`masked_fill`

### Q23. Dropout 的粒度：**逐元素**，不是「逐行」

**准确说法是「逐元素独立」**：mask 的形状和 `x` 完全一样 `(B,T,768)`，**一个 mask 元素管一个 x 元素**。

```
x:     (B, T, 768)
mask:  (B, T, 768)     ← 每个位置一枚硬币，互不相关
        ↓
y = x * mask / (1 - p)
```

**`nn.Embedding` 和 `nn.Dropout` 的本质差别**：

| | `nn.Embedding` | `nn.Dropout` |
|---|---|---|
| 输入 | **整数索引**（地址） | **浮点张量**（数据） |
| 输出怎么来 | 按索引**取行** | 按 mask **逐元素乘** |
| 元素之间有关联吗 | ✅ **强关联**：同一行的 768 个数是一个整体 | ❌ **零关联** |
| 随机吗 | ❌ 完全确定 | ✅ 每次不同 |
| 有参数吗 | ✅ 38.6M | ❌ 没有 |
| `eval()` 有区别吗 | ❌ 一样 | ✅ 变成恒等映射 |
| 输出的「新内容」来自 | **另一张表** | **输入本身**（一部分被打成 0） |
| 形状 | **多一维** | **完全不变** |

**两个能验证「逐元素」的推论**：

```python
torch.manual_seed(0)
d = nn.Dropout(0.1); d.train()
x = torch.ones(2, 3, 768)
y = d(x)

print((y == 0).sum(-1))
# tensor([[77, 82, 71],
#         [80, 74, 79]])   ← 每个位置都不一样，但都在 77 附近（768×10%）

print((y == 0).all(-1).any())    # False ← 永远不可能「整行全 0」
```

一整行 768 个元素**同时**被关掉的概率是 $0.1^{768}$——宇宙寿命内不会发生。**这正是「逐元素」和「逐行」的判决性区别。**

**每行挑中的是「不同的通道集合」**（不是「所有行都关同样的通道」）。

**`p = 0.1` 的三个补充**：

1. **只是期望**：每行 `77 ± 8`（二项分布波动）
2. **只在训练时关**，推理时全部打开（`eval()` = 恒等映射）
3. **保留下来的元素被放大**（inverted dropout）：
   ```python
   # 训练时:  x = x * mask / (1 - p)   → 保留的数值 ×1.111
   # 推理时:  x = x                     → 不缩放
   ```
   目的是让训练时的**期望**和推理时的实际值一致。

**Dropout ≠ 残差连接**：

| | Dropout | 残差连接 (Residual / shortcut) |
|---|---|---|
| 写法 | `x = drop(x)` | `x = x + shortcut` |
| 做什么 | **随机把元素置 0** | **把输入原样加回输出** |
| 解决什么 | **过拟合**（正则化） | **深层网络梯度消失/退化** |
| 随机吗 | ✅ 随机 | ❌ 完全确定 |
| 有参数吗 | 没有 | 没有 |

**两者只是碰巧出现在同一个模型里**，而且离得很近：

```python
x = self.drop_emb(x)        # dropout
x = self.trf_blocks(x)      # 里面每层都有残差: x = x + shortcut
```

**书里用一个 `drop_rate = 0.1` 对应 GPT-2 的三处 dropout**：

| GPT-2 配置名 | 书里对应 | 位置 |
|---|---|---|
| `embd_pdrop` | `drop_emb` | 嵌入输出之后 |
| `attn_pdrop` | `att` 里的 `self.dropout` | 注意力权重上 |
| `resid_pdrop` | `drop_shortcut` | 残差分支上 |

### Q24. 第 7 行：`x = self.trf_blocks(x)` —— 这是**前向传播**，不是训练！

**训练是 5 步，`GPTModel.forward` 只占第 1 步**：

```python
for in_idx, targets in train_loader:
    logits = model(in_idx)              # ① 前向传播  ← GPTModel.forward 只做这一步
    loss = F.cross_entropy(...)         # ② 算损失
    loss.backward()                     # ③ 反向传播 → 算出梯度
    optimizer.step()                    # ④ 更新参数  ★★ 真正「训练」发生在这里
    optimizer.zero_grad()               # ⑤ 清空梯度
```

**判决性证据**：

```python
w_before = model.tok_emb.weight.detach().clone()
_ = model(in_idx)                                # 跑完整 forward
torch.equal(model.tok_emb.weight, w_before)      # True ← 参数【一个都没变】
```

**而且：一个从没训练过、参数全是随机的模型，这行代码照样跑得通。**

**「训练」这个词有三个含义，别混**：

| 说法 | 实际指什么 | 是「训练」吗 |
|---|---|---|
| `model.train()` | **模式开关**：打开 dropout | ❌ 只是开关 |
| 训练循环（5 步） | 整个**训练阶段** | ✅ |
| `optimizer.step()` | **参数更新** | ✅ 核心动作 |

**给个公道：它确实「参与」训练**：

```
前向传播 ──建立计算图──▶ 反向传播靠这张图回传梯度 ──▶ step() 才能更新参数
   ↑                                                      ↑
 这一步                                                  训练真正发生的地方
```

`with torch.no_grad(): model(x)` —— 计算图不建了，这行照样算，但再也无法反向传播。

### Q25. 第 7 行到底干了什么 / 12 层是什么的层数？

**12 是 `TransformerBlock` 的层数，不是「多头注意力机制的层数」。**

```
trf_blocks = nn.Sequential(TransformerBlock × 12)
  │
  ├─ TransformerBlock 0
  │    ├─ LayerNorm
  │    ├─ MultiHeadAttention     ← 一个 block 里【只有 1 个】注意力模块
  │    │    └─ 内部切分成 12 个头 (n_heads)
  │    ├─ Dropout + 残差
  │    ├─ LayerNorm
  │    ├─ FeedForward (768 → 3072 → 768)
  │    └─ Dropout + 残差
  ├─ ...
  └─ TransformerBlock 11
```

**两个「12」别混（真陷阱）**：

| 参数 | 值 | 含义 | 方向 |
|---|---|---|---|
| `n_layers` | 12 | TransformerBlock 的个数 | **纵向堆叠**（深度） |
| `n_heads` | 12 | 每个注意力模块内部切几份 | **横向切分**（宽度） |

**GPT-2 small 恰好两个都是 12，是巧合**（GPT-2 medium 是 24 层 × 16 头）。

**每个 block 里的分工**：

| 子层 | 作用范围 | 干什么 |
|---|---|---|
| **MultiHeadAttention** | **跨位置** | 看左边所有位置，加权收集信息 |
| **FeedForward** | **逐位置** | 每个位置自己加工（768→3072→768） |

**一句话：注意力负责「和别的 token 沟通」，FFN 负责「自己想明白」。**

**这一行是整个模型里唯一让 token 之间发生信息交换的地方**：

| 阶段 | token 之间有交互吗 |
|---|---|
| `tok_emb` / `pos_emb` | ❌ 每个位置各查各的 |
| **`trf_blocks`（attention）** | ✅ **唯一跨位置交互的地方** |
| FFN | ❌ 逐位置独立 |
| `out_head` | ❌ 逐位置独立 |

> **在第 7 行之前，`x` 只是「B×T 个互不相干的向量」；从这一行开始，它才真正成为一个「序列」。**

**参数账（反直觉）**：

| 部分 | 计算 | 参数量 |
|---|---|---|
| attention（Q/K/V + out_proj） | 4 × 768² | ≈ **2.36M** |
| FFN | 768×3072 + 3072×768 | ≈ **4.72M** |
| 每层合计 | | ≈ 7.08M |
| **12 层合计** | | ≈ **85M** |
| 加 `tok_emb` 38.6M + `pos_emb` 0.79M | | **≈ 124M** |

**FFN 的参数是 attention 的两倍。** 很多人以为「Transformer 的主角是注意力」，但从参数占用看，**FFN 才是大头**。

### Q26. 第 8 行：`x = self.final_norm(x)`

**形状不变** `(B,T,768) → (B,T,768)`。`final_norm = LayerNorm(768)`，只在最后一维上归一化。

**为什么需要这个 `final_norm`？—— Pre-LN 的后果**

```python
x = self.norm1(x)  →  x = self.att(x)  →  x = x + shortcut   # 输出是【残差和】
x = self.norm2(x)  →  x = self.ff(x)   →  x = x + shortcut   # 输出还是【残差和】
```

**归一化都发生在子层的「入口」，而子层的「出口」是相加的结果——没被归一化。** 所以堆完 12 层后 `x` 是没归一化过的，而 `out_head` 是线性层，输入尺度过大会出问题 → 需要补一次归一化。

**它是有参数的层**（和 dropout 相反）：

| 层 | 形状变吗 | 有参数吗 |
|---|---|---|
| `drop_emb` | 不变 | ❌ |
| `trf_blocks` | 不变 | ✅ 约 85M |
| **`final_norm`** | 不变 | ✅ **768 个 `scale` + 768 个 `shift`** |

全部 LayerNorm 参数加起来 `(12×2+1) × 1536 ≈ 38K`，只占 124M 的 **0.03%**。

### Q27. 第 9 行：`logits = self.out_head(x)` —— `(B, T, 50257)`

**`nn.Linear(768, 50257, bias=False)`**：

```python
self.out_head.weight.shape      # (50257, 768)   ← 参数（out, in）
```

**形状推导**：

```
x:        (B,      T,   768)
W.T:      (          768, 50257)     ← 运算里实际用的是转置
──────────────────────────────────
x @ W.T:  (B,      T,   50257)
```

**规则：最后一维按矩阵乘的规则变（768 → 50257），前面的所有维原样保留。**

**⚠️ 参数存储是 `(out, in)` 而不是 `(in, out)`**：

| 说法 | 对不对 |
|---|---|
| 「`(768, 50257)` 和 `(B,T,768)` 做运算」 | ✅ 对（说的是 `x @ W.T`） |
| 「参数形状是 `(768, 50257)`」 | ❌ 存储的是 `(50257, 768)` |
| `print(model.out_head.weight.shape)` 会打出 `(50257, 768)` | ✅ 对 |

**「只在最后一个维度上计算」等价于 B×T 个独立的运算**：

```python
for b in range(B):
    for t in range(T):
        out[b, t] = x[b, t] @ W.T          # (768,) @ (768,50257) → (50257,)
```

**`B` 和 `T` 从未被混合。**

**和 Embedding 是镜像**：

| | `tok_emb`（Embedding） | `out_head`（Linear） |
|---|---|---|
| weight 形状 | `(50257, 768)` | `(50257, 768)` ← **一样！** |
| 运算 | `W[idx]` **取行** | `x @ W.T` **矩阵乘** |
| 输入 | `(B, T)` 整数 | `(B, T, 768)` 浮点 |
| 输出 | `(B, T, 768)` | `(B, T, 50257)` |
| 最后一维 | **新增**的 | **被替换**的 |
| 方向 | 词 ID → 向量 | 向量 → 词表分数 |

> **Embedding 是「加最后一维」，Linear 是「换最后一维」。** 两者 weight 形状相同（这正是**权重绑定**能成立的基础）。

### Q28. `logits` 里那些数字是什么含义？

```
logits[b, t, v] = "第 b 条序列、第 t 个位置，模型认为【下一个 token 是词 v】的分数"
```

**是「打分」，不是「概率」**：

```
位置 t 的 logits:  [ 2.1,  -1.3,   0.5,   8.7,   0.2 ]
对应候选:          ["the", "cat", "sat",  "on", "mat"]
→ 8.7 最大，模型最倾向于 "on"
```

| 性质 | logits | softmax 之后 |
|---|---|---|
| 取值范围 | 任意实数（可正可负） | 0 ~ 1 |
| 加起来等于 1 吗 | ❌ | ✅ |

**一个很好用的直觉：`out_head` 的每一行是「某个词的模板」**

$$z_v = x \cdot W_v = \sum_{d=1}^{768} x_d \cdot W_{v,d}$$

- `W` 的**第 v 行** = 词 v 的「检测模板」
- 当前位置的向量 `x` 和这个模板做**点积**
- **点积越大 = 越匹配 = 分数越高**

**这也解释了权重绑定为什么自然**：`tok_emb` 的第 v 行是「词 v 的向量」，`out_head` 的第 v 行是「词 v 的模板」——**它们可以是同一份东西**。

**最重要的含义：这是 B×T 次预测，不是 1 次**

```
logits[0, 0, :]  →  预测 "位置 0 的下一个 token"
logits[0, 1, :]  →  预测 "位置 1 的下一个 token"
...
logits[B-1, T-1, :] → 预测 "最后一个位置的下一个 token"
```

**一次 forward，得到 B×T 个训练信号。** B=10、T=1024 的话，一次前向就有 **10240 个预测**。

**训练时怎么用（连到第五章）**：

```python
logits = model(input_batch)                    # (B, T, 50257)
loss = F.cross_entropy(
    logits.flatten(0, 1),                      # (B*T, 50257)  ← 展平成 B*T 个问题
    target_batch.flatten()                     # (B*T,)        ← B*T 个正确答案
)
```

**`target` 就是 `input` 右移一位**（位置 t 的答案是位置 t+1 的 token）。

**一个必须记住的语义错位**：

```
logits[:, t, :] 是关于 in_idx[:, t+1] 的预测
```

**⚠️ 一个很有用的数量级**：`logits` 是**整个 forward 里最大的激活值**：

| 张量 | 元素个数 | 内存（fp32） |
|---|---|---|
| `tok_embeds`（B=8,T=1024） | 6.3M | 25 MB |
| attention 分数 `(B,H,T,T)` | 100.7M | 403 MB |
| **`logits`（B=8, T=1024）** | **411.7M** | **约 1.65 GB** ⚠️ |

**`logits` 比注意力矩阵还大 4 倍**——这才是大模型训练真正的显存大头。

### Q29. 为什么这里**没有 softmax**？

**对，`forward` 里确实没有 softmax —— 这是刻意设计。** `logits` 这个词的定义就是「**过 softmax 之前的原始分数**」。

**四个理由**：

**① 训练时 `cross_entropy` 内部已经做了**

```python
loss = F.cross_entropy(logits, targets)     # 官方要求传【未归一化】的 logits
```

它内部等价于 `log_softmax` + `NLLLoss`。如果先 softmax 再传进去，就等于**做了两次**：

| 做法 | loss（实测） |
|---|---|
| 正确（传 logits） | **0.00188** |
| 错误（先 softmax） | **0.90623** ← 放大 480 倍 |

（正确答案概率本来是 `0.998`，被二次 softmax 压到 `0.404`。）

**② 数值稳定性**：`cross_entropy` 内部用 log-sum-exp 技巧（先减最大值），不会上溢/下溢

**③ 推理时不同解码策略需要不同的处理，而且必须在 logits 上做**

| 策略 | softmax 加在哪 |
|---|---|
| **贪心 greedy** | **根本不需要** |
| **温度采样** | `softmax(logits / T)` —— **温度必须在 softmax 之前** |
| **top-k / top-p** | 先按 logits 截断，再 softmax |
| **beam search** | 用 log-prob 更稳 |

**如果模型内部写死了 softmax，上面这些全都没法做了。**

**④ 关注点分离**：模型只负责打分，怎么用是调用者的事

**书里 softmax 在哪？在模型外面**：

```python
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)                 # ← 模型只给分数
        logits = logits[:, -1, :]                    # ★ 只取最后一个位置
        probas = torch.softmax(logits, dim=-1)       # ★ softmax 在模型外
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
```

**注意 `dim=-1`**：在词表那一维上归一化。

**彩蛋：书里那步 softmax 是多余的** —— `argmax(softmax(z)) == argmax(z)`（softmax 单调递增，不改变大小关系）。

### Q30. 最终那个 `(50257,)` 概率向量

**大方向对，三处精修。**

**精修一：`(B,T,50257)` 不是整体塌缩，而是先切片**

```python
logits = model(idx_cond)                    # (B, T, 50257)
logits = logits[:, -1, :]                   # (B, 50257)  ★ 只取【最后一个位置】
probas = torch.softmax(logits, dim=-1)      # (B, 50257)  概率
idx_next = torch.argmax(probas, dim=-1)     # (B, 1)      下一个 token ID
```

**为什么只留最后一个？**

| 位置 | 预测关于什么 | 生成时有用吗 |
|---|---|---|
| `logits[:, 0, :]` | 第 1 个 token | ❌ 早就是已知的 |
| ... | ... | ❌ |
| **`logits[:, T-1, :]`** | **「下一个」token** | ✅ **只有这个有用** |

**精修二：是 `(B, 50257)` 向量**，B=1 时才恰好是 `(50257,)`

**精修三（最重要）：不是「每行对应 token ID」，而是「下标就是 token ID」**

> **下标（index）= token ID；值（value）= 该 token 的概率。**

| 下标 v | token | logit | 概率 |
|---|---|---|---|
| 0 | `"!"` | 2.1 | 0.0081 |
| 1 | `"\""` | −1.3 | 0.0003 |
| **3** | **`"on"`** | **8.7** | **0.9880** ← 最大 |
| ... | ... | ... | ... |

所以 `argmax` 的结果**直接就是 token ID**，不需要任何映射表。

**这就是词表顺序和概率向量下标「天然对齐」的原因。**

**三个实践提醒**：

1. `argmax` 之前不需要 softmax
2. **温度必须加在 softmax 之前**：`softmax(logits / T)`，不能 `softmax(logits) / T`
3. `(B,50257)` 里**每一行**都是一个合法的概率分布（和为 1），不是「整张表加起来等于 1」

### Q31. 整个模型的最精炼总结

$$\texttt{(B, T)} \;\longrightarrow\; \texttt{(B, T, vocab\_size)}$$

| | 输入 `in_idx` | 输出 `logits` |
|---|---|---|
| 形状 | `(B, T)` | `(B, T, 50257)` |
| **位置数** | B × T | **B × T（一模一样）** |
| **每个位置的载荷** | **1 个整数**（token ID） | **50257 个浮点数**（分数） |
| dtype | int64 | float32 |
| 含义 | 「第 t 位是**哪个**词」 | 「第 t 位的**下一个**词最可能是谁」 |

> **模型没有增加或减少任何位置，它只是把每个位置的「一个编号」换成了「一整张打分表」。**

**中间那 768 是纯内部的**——`emb_dim` 从头到尾**不出现在对外接口上**。改 `emb_dim` 会改参数量和中间表示宽度，但输入输出形状一点不变。

---

## 6. 前向传播 ≠ 训练

（内容已并入 [Q24](#q24-第-7-行x--selftrf_blocksx--这是前向传播不是训练)，此处仅保留要点）

| | 前向传播 forward | 训练 |
|---|---|---|
| 做什么 | 输入 → 输出（算预测） | forward + loss + backward + step |
| 改参数吗 | ❌ 只读 | ✅ 改 |
| 谁负责 | `model(x)` | 外层的训练循环 |

**`GPTModel.forward` 整个函数只做「前向传播」这一件事，一行参数都没改。**

---

## 7. LayerNorm（4.2）

### Q32. 「这些代码没实现归一化，是后来的 `DummyLayerNorm` 实现的」？

**一半对一半不对，要拆成三件事。**

**① `GPTModel.forward` 确实不实现归一化 —— 这部分对**

```python
x = self.final_norm(x)        # 归一化的【数学】不在这一行里
```

**这是有意的分层**：

| 谁 | 负责什么 |
|---|---|
| `GPTModel.forward` | **在哪归一化**（结构 / 接线） |
| `LayerNorm` 类 | **怎么归一化**（数学） |

**② 但 `DummyLayerNorm` 也没有实现归一化 —— 这部分不对**

`DummyLayerNorm` 是个**空壳**：

```python
class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()           # 没有参数，没有逻辑

    def forward(self, x):
        return x                     # ★ 原样返回，什么都没做
```

**它的存在只是为了「先把管道搭起来跑通」**——检查形状对不对、数据流通不通。

**③ 真正的归一化在 4.2 节手写的 `LayerNorm` 类里**

```python
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))    # 可学习的 γ
        self.shift = nn.Parameter(torch.zeros(emb_dim))   # 可学习的 β

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
```

**书的顺序是「先搭骨架、再填肉」**：

| | `DummyGPTModel`（4.1） | `GPTModel`（4.6） |
|---|---|---|
| `tok_emb` / `pos_emb` | 真的 `nn.Embedding` | 同 |
| `drop_emb` | 真的 `nn.Dropout` | 同 |
| `trf_blocks` | `DummyTransformerBlock`（`return x`） | 真的 `TransformerBlock` |
| `final_norm` | **`DummyLayerNorm`（`return x`）** | **真的 `LayerNorm`** |
| `out_head` | 真的 `nn.Linear` | 同 |
| 目的 | **验证形状 / 数据流** | 真正的模型 |

**`DummyGPTModel` 里真正干活的只有 embedding、dropout 和 out_head。**

**⚠️ 容易读串的提醒**：`DummyGPTModel.forward` 和 `GPTModel.forward` **长得几乎一模一样**。分辨看 `final_norm = ...` 那行写的是哪个类。

**④ 一个值得留意的小细节：换真实现时调用点一个字都不用改**

```python
self.final_norm = DummyLayerNorm(cfg["emb_dim"])   # 4.1：签名 (normalized_shape, eps)
self.final_norm = LayerNorm(cfg["emb_dim"])        # 4.6：签名 (emb_dim)
                        └──────┬──────┘
                     一模一样，只是类名换了
```

**书里刻意让两个类的构造签名兼容，所以换真实现时的 diff 极小。**

**⑤ 整个第 4 章的核心不变式**

| 4.x 节 | 把什么换成真的 | 输入形状 | 输出形状 |
|---|---|---|---|
| 4.2 | `DummyLayerNorm` → `LayerNorm` | `(B,T,768)` | `(B,T,768)` **不变** |
| 4.3 | 新增 `GELU` + `FeedForward` | `(B,T,768)` | `(B,T,768)` **不变** |
| 4.4 | 新增残差 | `(B,T,768)` | `(B,T,768)` **不变** |
| 4.5 | `DummyTransformerBlock` → `TransformerBlock` | `(B,T,768)` | `(B,T,768)` **不变** |
| 4.6 | `DummyGPTModel` → `GPTModel` | `(B,T)` | `(B,T,50257)` |

> **每换一个真实实现，跑一遍看形状有没有变**——没变说明接对了。

**⑥ 一个预告**

真模型参数是 **163,009,536 ≈ 163M**（内存约 622 MB）。GPT-2 论文报的是 **124M**——差的正好是 `out_head` 那 38.6M：

> GPT-2 用了**权重绑定**：`out_head.weight = tok_emb.weight`。163M − 38.6M ≈ 124M。

### Q33. 均值、方差怎么算

**均值 = 平均值**：

$$\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$$

**方差 = 离差平方的平均（三步：离差 → 平方 → 平均）**：

$$\text{Var}(x) = \frac{1}{n}\sum_{i=1}^{n}\underbrace{(x_i - \bar{x})^2}_{\text{离差}\to\text{平方}}$$

**手算 `[1,2,3,4,5]`**：

| 步骤 | 计算 | 结果 |
|---|---|---|
| ① 均值 | (1+2+3+4+5)/5 | **3** |
| ② 离差 | 1−3, 2−3, 3−3, 4−3, 5−3 | `[-2,-1,0,1,2]` |
| ③ 离差平方 | 4, 1, 0, 1, 4 | — |
| ④ 平方的平均 = **方差** | (4+1+0+1+4)/5 | **2** |
| ⑤ 开根号 = **标准差** | √2 | **≈ 1.414** |

**⚠️ 为什么必须平方？因为离差的平均恒等于 0！**

```
离差:      [-2, -1,  0,  1,  2]
平均离差:  (-2 - 1 + 0 + 1 + 2) / 5 = 0/5 = 0     ← 永远是 0
```

**这是数学恒等式**：$\sum(x_i - \bar{x}) = \sum x_i - n\bar{x} = 0$。正负必然抵消。所以：

| 做法 | 结果 |
|---|---|
| 离差直接平均 | 恒等于 0 ❌ |
| **离差平方后平均** | 一个正数 ✅ **这就是方差** |
| 离差取绝对值再平均 | 也可以（平均绝对偏差），但数学性质差 |

**为什么还要标准差？因为方差量纲是「平方」的**：

| 数据 | 单位 | 方差 | 标准差 |
|---|---|---|---|
| 身高 | cm | 100 **cm²** | 10 **cm** |

**"100 cm²" 没法直观感受；"10 cm" 才能和身高直接比。** 所以归一化时除的是**标准差**。

**直观感受：中心相同、分散不同**

| 数据 | 均值 | 离差 | 方差 | 标准差 |
|---|---|---|---|---|
| `[48,49,50,51,52]` | 50 | `[-2,-1,0,1,2]` | **2** | 1.41 |
| `[30,40,50,60,70]` | 50 | `[-20,-10,0,10,20]` | **200** | 14.1 |

**均值一样，方差差 100 倍。**

**两个独立的旋钮**：

| 操作 | 均值 | 方差 |
|---|---|---|
| 全体 `+5`（平移） | +5 | **不变** |
| 全体 `×2`（缩放） | ×2 | **×4**（标准差 ×2） |

**所以 `(x - mean) / std` 正好是两刀**：先平移消掉「位置」，再缩放消掉「尺度」。

**⚠️ 一个必须知道的坑：除以 `n` 还是 `n−1`**

```python
x.var(unbiased=False)    # 除以 n      （总体方差）
x.var(unbiased=True)     # 除以 n-1    （样本方差，Bessel 校正）
```

| | `[1,2,3,4,5]` (n=5) | 768 维向量 (n=768) |
|---|---|---|
| 除以 n | 10/5 = **2** | 基准 |
| 除以 n−1 | 10/4 = **2.5** | 只差 0.13% |
| 相差 | **25%** | 可忽略 |

**书里写 `unbiased=False` 是必须的——PyTorch 的 `torch.var` 默认是 `unbiased=True`！**

**代码验证**：

```python
x = torch.tensor([1., 2., 3., 4., 5.])
mean = x.mean(); dev = x - mean; sq = dev ** 2; var = sq.mean(); std = var.sqrt()
print(dev.mean())                    # tensor(0.)  ← 离差的平均恒为 0

# 等价写法
torch.allclose(x.var(unbiased=False), ((x - x.mean(-1, keepdim=True)) ** 2).mean(-1))  # True
```

### Q34. 「均值 0、方差 1」的目的是什么？

**先确认**：均值为 0 ⟺ 所有元素加起来 = 0（因为 `mean = sum/n`）。

**但注意**：不是「每个元素都是 0」，也不是「恰好一半正一半负」。

**四个理由，由浅入深**：

**① 统一尺度 —— 给整条链路装稳压器**

`tok_emb + pos_emb` 的向量长度约 **39**。经过 12 层反复的「线性加权 + 残差相加」，尺度会漂移：

| 尺度 | 后果 |
|---|---|
| 太大 | softmax 过饱和 → 梯度趋近 0 → **学不动** |
| 太小 | 信号被淹没 → **也学不动** |

**② 消掉「平移」和「缩放」，让后续层只关心「形状」**

> 判断两个人长得像不像，**先把两张照片缩放到同一尺寸、对齐到同一位置**，再去比较。否则你比的其实是「尺寸和位置」，不是「长相」。

**数学上很清楚**：`(x - mean) / std` 之后，平移和缩放都被固定成了常数，这两个自由度被消掉了。

**③ 残差是加法，偏移会累积**

```
如果每层输出都带着 +5 的偏移：
第 1 层后 ≈ x₀ + 5
第 12 层后 ≈ x₀ + 60     ← 偏移累积，数值范围被吃掉一大块
```

**均值归零，让残差相加保持「平衡」。**

**④ 让后续层的输入分布稳定**（历史动机，出自 BatchNorm 论文）

网络训练时，前面层参数一变，后面层收到的输入分布就跟着变。归一化把分布的中心和宽度固定下来。

（这个解释后来有人说不是主因、真正起作用的是「平滑了损失曲面」——但实用效果明确。）

**为什么偏偏是 1？**

因为 **1 是乘法中性元，0 是加法中性元**：

| 值 | 是哪个运算的中性元 |
|---|---|
| 均值 = **0** | 加法：`x + 0 = x` |
| 方差 = **1** | 乘法：`x × 1 = x` |

**所以 (0, 1) 是「不做任何改变」的标准参考系。**

**这也解释了 LayerNorm 里的参数初始化**：

```python
self.scale = nn.Parameter(torch.ones(emb_dim))    # = 1
self.shift = nn.Parameter(torch.zeros(emb_dim))   # = 0
```

**`scale=1, shift=0` = 「先别偏离这个标准参考系」**，让网络一开始就在良好数值条件下训练；之后模型自己决定要不要学出别的尺度或偏移。

> **归一化负责「把一切拉回标准」，`scale/shift` 负责「如果标准不合适，你有权改」——但改的方向由数据决定，而不是一上来就随机拧。**

**一个漂亮的验证：归一化后，平方和 = 元素个数**

$$\sum x_i^2 = n \cdot \frac{\sum x_i^2}{n} = n \cdot \text{Var} = n$$

```
[-1.414, -0.707, 0, 0.707, 1.414]
平方:  [2, 0.5, 0, 0.5, 2]
平方和 = 5 = n  ✅
```

**所以 768 维向量归一化后，平方和恰好是 768**（向量长度 = √768 ≈ 27.7）。这和 `N(0,1)` 初始化的嵌入向量长度一样——因为 `N(0,1)` 本来就是「均值 0、方差 1」。

### Q35. 🔴 归一化不是 softmax 就行吗？为什么要专门搞一个 LayerNorm？【盲点 B1】

**根源：「归一化」这个词被滥用了**，它至少指四件不同的事：

| 中文 | 英文 | 做什么 |
|---|---|---|
| **概率归一化** | softmax | 让**加起来 = 1** |
| 数据归一化 | min-max scaling | 缩放到 `[0, 1]` |
| 标准化 / z-score | standardization | 让**均值 0、方差 1** |
| **层归一化** | LayerNorm | 让**均值 0、方差 1**（特征维上） |

**softmax 归的是「和」，LayerNorm 归的是「中心和宽度」。这两件事毫无关系。**

**两者对照**：

| | **softmax** | **LayerNorm** |
|---|---|---|
| 约束 | **所有元素之和 = 1** | **均值 0、方差 1** |
| 输出范围 | `(0, 1)`，**全为正** | 有正有负，居中在 0 |
| 在哪一维上做 | 词表那一维（**跨候选**） | 特征维（**位置内部**） |
| 有参数吗 | ❌ | ✅ `scale` / `shift` |
| 用在哪 | **只在最后** | **每一层内部**，共 25 次 |
| 幂等吗 | ❌ **不幂等** | ✅ **幂等** |

**两个约束互相独立**：

| 数据 | 和为 1？ | 均值 0、方差 1？ |
|---|---|---|
| `[0.5, 0.5]` | ✅ | ❌（均值 0.5，方差 0） |
| `[-10, 10]` | ❌（和为 0） | ❌（方差 100） |
| `[-1.414, 0, 0, 1.414]` | ❌（和为 0） | ✅ |

**数学上的精确区别：各自丢掉了什么自由度**

| 变换 | softmax | LayerNorm |
|---|---|---|
| `x + b`（**平移**） | **不变** | **不变** |
| `a·x`（**缩放**） | **会变**（正是「温度」的原理） | **不变** |

实测：

```
x = [1, 2, 3, 10]
LN(x)         = [-0.8485, -0.5657, -0.2828, 1.6971]
LN(5x)        = [-0.8485, -0.5657, -0.2828, 1.6971]   ✅ 一样
LN(x + 100)   = [-0.8485, -0.5657, -0.2828, 1.6971]   ✅ 一样
LN(3x - 7)    = [-0.8485, -0.5657, -0.2828, 1.6971]   ✅ 一样
```

> **softmax 只丢掉「平移」；LayerNorm 把「平移」和「缩放」两个都丢掉。**
> 这个差别正是它们各自的目的：softmax 要概率分布，所以**缩放必须有效**（温度靠它调）；LayerNorm 要固定尺度，所以**缩放必须被消掉**。

**决定性证据：反复 softmax 会让信息死掉**

把 `[1, 2, 3]` 反复 softmax（实测）：

```
第0次: [1.     2.     3.    ]   ← 原始分数，区分度明显
第1次: [0.09   0.2447 0.6652]
第2次: [0.2535 0.2959 0.4506]   ← 差异在快速消失
第3次: [0.3066 0.3199 0.3734]
第4次: [0.3244 0.3288 0.3468]   ← 趋于 [1/3, 1/3, 1/3]
```

原因：softmax 输出被压在 `(0,1)` 且总和恒为 1，768 维的话**每个数平均只有 1/768 ≈ 0.0013**，每过一层再压一次，**指数级衰减**。

对比 LayerNorm 反复套（实测）：

```
第0次: [ 1.     2.     3.    10.    ]   mean=4.0   var=12.5
第1次: [-0.8485 -0.5657 -0.2828 1.6971]  mean=0.0   var=1.0    ← 一步到位
第2次: [-0.8485 -0.5657 -0.2828 1.697 ]  mean=0.0   var=1.0    ← 几乎没变
第3次: [-0.8485 -0.5657 -0.2828 1.697 ]  mean=0.0   var=1.0    ← 稳定了
```

> **LayerNorm 是幂等的；softmax 不是。**
> **这就是为什么 LayerNorm 能在 12 层里用 25 次，而 softmax 只能出现一次。**

**另外两个致命理由**：

**① 残差连接会彻底失效**

| 要求 | softmax | LayerNorm |
|---|---|---|
| 能和 `x` 同尺度 | ❌ 被压在 (0,1) 且和为 1 | ✅ |
| 能表达「调低某个特征」 | ❌ **全为正，只能往上加** | ✅ 有正有负 |
| 可加性 | ❌ `softmax(a+b) ≠ softmax(a)+softmax(b)` | ✅ 逐元素，可加 |

**softmax 输出全为正、总和恒为 1**，加到 `x` 上等于「只能给每个特征加一个正数、总量固定」——**根本无法表达「减弱某些特征」**。

**② 会让特征互相「抢占配额」**

softmax 是**竞争性**的（总和固定为 1）。放在中间层，768 个特征就变成了「互相争夺固定配额」。而 LayerNorm 只在位置内部做整体平移+缩放，**不改变特征之间的相对关系**。

**分工总结**：

```
in_idx (B,T)
   │
   ├─ Embedding ──────────── 查表
   │
   ├─ 12 × TransformerBlock
   │     ├─ LayerNorm   ← 每层入口，稳尺度  ★ 25 次
   │     ├─ Attention
   │     ├─ LayerNorm
   │     ├─ FFN
   │     └─ 残差（要求修改量与 x 同量级）
   │
   ├─ final_norm            ← 第 25 次
   │
   ├─ out_head              →  logits (B,T,50257)   原始分数
   │
   └─ softmax               ← ★ 只在最后，而且【在模型外面】 ★ 1 次
         │
         └─ 概率分布 → argmax / 采样 → 下一个 token
```

> **LayerNorm 是「过程控制」（训练能不能进行下去）；softmax 是「结果转换」（输出怎么解读）。**

### Q36. LayerNorm 输出的 Mean 不是 0（浮点误差 + 打印设置）

**现象**：

```
Mean:
 tensor([[-2.9802e-08],
        [ 0.0000e+00]], grad_fn=<MeanBackward1>)
```

而书上显示 `0.0000`。

**答案：你的输出是对的，`-2.9802e-08` 就是浮点数的 0。**

**书上显示成 `0.0000` 的原因：书里在前面设过**

```python
torch.set_printoptions(sci_mode=False)
```

**关掉科学计数法之后，`-2.9802e-08` 就会被打印成 `-0.0000`。**

**为什么得不到精确的 0？** 数学上 $\sum(x_i - \bar{x}) = 0$ 精确成立，但计算机里：

| 来源 | 说明 |
|---|---|
| **减法舍入** | `x_i - mean` 每次都有舍入误差 |
| **求和顺序** | 浮点加法不满足结合律 |
| **`eps`** | 除以 `sqrt(var + 1e-5)` 而不是 `sqrt(var)` |

float32 的相对精度是 `1e-7` 左右，所以残留 `~1e-8` 的误差是必然的。

**顺带：Variance 也不是精确的 1**

$$\text{Var}\!\left(\frac{x-\bar{x}}{\sqrt{\text{var}+\epsilon}}\right) = \frac{\text{var}}{\text{var}+\epsilon} < 1$$

`var ≈ 1` 时结果是 $1/(1+10^{-5}) \approx 0.99999$——**略小于 1**，所以显示成 `0.9999`。**书上也是 `0.9999` 和 `1.0000`，同一个现象。**

**怎么判断「算对了」——用容差，别用 `==`**：

```python
print(mean.abs().max())                                          # ≈ 2.98e-08
print(torch.allclose(mean, torch.zeros_like(mean), atol=1e-6))   # True ✅
print(torch.allclose(var, torch.ones_like(var), atol=1e-4))      # True ✅
```

**这就是 `eps` 的取舍：用一点点精度换「方差为 0 时不产生 `nan`」。**

**🔴 顺手记一个习惯**：

> **读这本书时先跑一次 `torch.set_printoptions(sci_mode=False)`**，后面几章还会反复出现 `1e-8`、`1e-5` 这种「其实是 0」的显示。

---

## 8. FFN / GELU（4.3）

### Q37. FFN 为什么是 768 → 3072 → 768？「更丰富的表示空间」是什么意思？

```python
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),      # 768 → 3072
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),      # 3072 → 768
        )
    def forward(self, x):
        return self.layers(x)
```

**先肯定：只看矩阵形状，确实是两次矩阵乘。**

$$x_{768} \xrightarrow{W_1\ (3072\times768)} h_{3072} \xrightarrow{\text{GELU}} h'_{3072} \xrightarrow{W_2\ (768\times3072)} y_{768}$$

**但「GELU 夹在中间」让它彻底不再是矩阵乘链。**

**决定性算术：没有 GELU，这个结构是纯浪费**

$$y = (xW_1^{\top})W_2^{\top} = x\,(W_2W_1)^{\top}$$

`W_2 @ W_1` 形状是 `(768, 768)`——**一个普通的单层线性层**。

| 结构 | 参数量 |
|---|---|
| `Linear(768→3072)` + `Linear(3072→768)` | **4,718,592** |
| 等价的单个 `Linear(768→768)` | 589,824 |
| **比值** | **8 倍** |

> **去掉 GELU：你花了 8 倍参数，只得到一个用 1/8 参数就能完整表达的映射。**

验证：

```python
lin = nn.Sequential(nn.Linear(768, 3072, bias=False),
                    nn.Linear(3072, 768, bias=False))
W_equiv = lin[1].weight @ lin[0].weight          # (768, 768)
x = torch.randn(4, 768)
print(torch.allclose(lin(x), x @ W_equiv.T))     # True ← 等价于单层线性
print(torch.linalg.matrix_rank(W_equiv))         # ≤ 768
```

**所以「扩张」本身不产生表达力，「扩张 + 非线性」才产生表达力。**

**那扩张到底买到了什么？三个视角：**

**视角 A：3072 个「新特征」= 3072 把刀（几何）**

$$h_j = \text{GELU}(w_j \cdot x + b_j), \quad j = 1 \dots 3072$$

**每个 $h_j$ 就是一个「新的特征」。** 几何上：**每个神经元相当于在 768 维空间里划一刀（一个超平面）。**

| 中间宽度 | 能划几刀 |
|---|---|
| 768 | 768 刀 |
| **3072** | **3072 刀** |

> **输入只有 768 维，但你用 3072 把刀去切它**——这就是「更丰富的表示空间」的字面含义：**能区分的模式数量上限由中间宽度决定，不由输入宽度决定。**

**视角 B：它是一个「键值记忆库」（最有解释力）**

来自论文 *Transformer Feed-Forward Layers Are Key-Value Memories*（Geva et al., EMNLP 2021）：

| 部件 | 扮演的角色 |
|---|---|
| $W_1$ 的**每一行** | 一个 **key**（「我在找什么样的输入模式」） |
| $w_j \cdot x$ | **匹配度** |
| **GELU** | **稀疏化**——只让匹配得上的少数几个通过 |
| $W_2$ 的**每一列** | 对应的 **value** |

$$y = \sum_j \underbrace{\text{GELU}(k_j \cdot x)}_{\text{这个模式匹配上了吗}} \cdot \underbrace{v_j}_{\text{匹配上就输出这个}}$$

**3072 个中间神经元 ≈ 3072 个「记忆槽位」。**

**这直接回答了「为什么要 4 倍」：你需要足够多的槽位来存放训练语料里的模式。**

旁证：ROME（Meng et al. 2022）发现**修改 FFN 权重可以直接改变模型「知道」的事实**，而改注意力层没这个效果 → **FFN 是事实性知识的主要存放地**。

**视角 C：展开 → 选择 → 压缩（信息瓶颈）**

```
768 维  ──展开──▶  3072 维  ──选择──▶  3072 维稀疏  ──压缩──▶  768 维
         第一层          GELU              第二层
        "摊开来"      "挑出有用的"         "总结回去"
```

| 步骤 | 作用 |
|---|---|
| **展开** | 把纠缠在一起的模式摊开，让它们在这个宽敞空间里**分开**表示 |
| **选择（GELU）** | 决定哪些区分方式**有用**，把其余压到 0 |
| **压缩** | 强制「总结」，防止只是简单「加了很多特征」 |

**「压回 768」这一步很关键**——它是一个瓶颈，逼模型把在宽敞空间里学到的东西**蒸馏成紧凑表示**再传给下一层。

**为什么恰好是 4 倍？经验值，没有理论保证。**

| 模型 | 中间宽度 / d_model |
|---|---|
| 原始 Transformer (2017) | 2048 / 512 = **4×** |
| GPT-2 | `4 * n_embd` = **4×** ← 书里用的 |
| Llama 系列 | `8/3 × d_model`（再取整到 256 的倍数）≈ **2.67×** |

Llama 缩小到 8/3 是因为**用了 SwiGLU（三个矩阵而不是两个）**，缩小中间宽度以保持总参数量可比。

**和注意力的分工**：

| | 多头注意力 | FFN |
|---|---|---|
| 作用范围 | **跨位置** | **逐位置** |
| 数学本质 | **加权平均**（凸组合） | **非线性变换** |
| 类比 | **通信** | **计算** |

> **Attention 负责「token 之间通信」，FFN 负责「每个 token 自己计算」。**
> **注意力的表达力其实有限**（只是加权求和），**真正做非线性加工的是 FFN。**

### Q38. GELU vs ReLU 的理解校正

**你的判断（三点）**：

| 说法 | 判定 |
|---|---|
| ReLU 负数全部是 0 | ✅ 对，而且是**真正的问题** |
| ReLU 在 0 点不可导 | ⚠️ **是不足，但几乎不是真问题** |
| GELU 光滑、可导、负数能参与 | ✅ 对 |
| 「节点不会停止学习，只是效率低」 | ✅ **方向完全对**，可精确化 |

**修正一：0 点不可导为什么不是真问题**

1. **输入恰好等于 0 的概率是零**——神经元的输入是 `w·x + b`，连续分布
2. **PyTorch 用次梯度兜底**，直接定义 `relu'(0) = 0`，不会报错

**这是数学表述上的瑕疵，不是 ReLU 失败的原因。**

**真正的问题：整个负半轴的梯度恒等于 0**

$$\text{ReLU}'(x) = 0 \quad \text{对【所有】} x < 0$$

**不是「在某一点是 0」，而是半条数轴上全是 0。** 后果是经典的 **dying ReLU**：输入长期落在负半轴 → 梯度恒为 0 → 权重永远收不到更新 → **永久死亡**。

**而且死掉的不只是一个神经元——它浪费的是 FFN 里的一个「记忆槽位」。**

**实测对比**（`GELU(x) = x·Φ(x)`）：

| x | GELU(x) | **GELU′(x)** | ReLU(x) | **ReLU′(x)** |
|---|---|---|---|---|
| −5.00 | −0.0000 | −0.0000 | 0 | **0** |
| −3.00 | −0.0040 | −0.0119 | 0 | **0** |
| −2.00 | −0.0455 | −0.0852 | 0 | **0** |
| −1.00 | −0.1587 | −0.0833 | 0 | **0** |
| **−0.75** | **−0.1700** | **0.0008** | 0 | **0** |
| −0.50 | −0.1543 | **+0.1325** | 0 | **0** |
| −0.25 | −0.1003 | **+0.3046** | 0 | **0** |
| 0.00 | 0.0000 | **0.5000** | 0 | 0（次梯度） |
| 0.50 | 0.3457 | 0.8675 | 0.5 | 1 |
| 1.00 | 0.8413 | 1.0833 | 1 | 1 |
| 2.00 | 1.9545 | 1.0852 | 2 | 1 |
| 5.00 | 5.0000 | 1.0000 | 5 | 1 |

**三件事值得看**：

**① `GELU′(0) = 0.5`** ——不是 1，也不是「未定义」。曲线在这里**没有任何折角**（其实 GELU 在整个定义域都无穷可导，不只 0 点）。

**② 在 `(-0.75, 0)` 这段负区间，梯度是正的、而且不小**

```
x = -0.25  →  GELU' = 0.30     （ReLU: 0）
x = -0.50  →  GELU' = 0.13     （ReLU: 0）
```

**这就是「负数也参与学习」的精确含义。**

**③ 但 `x < -0.75` 时梯度会变号（变成负数），并逐渐趋近 0**

```
x = -1  →  GELU' = -0.083
x = -2  →  GELU' = -0.085
x = -5  →  GELU' ≈ 0
```

这是**非单调性**的直接后果：GELU 在 `x ≈ -0.75` 处有个**极小值 −0.17**，过了这个点函数开始「回升」，所以斜率翻成负的。

**精确化后的说法**：

| 区域 | ReLU | GELU |
|---|---|---|
| `x > 0` | 梯度 1（满速） | 梯度 0.5 ~ 1.08 |
| `-0.75 < x < 0` | **梯度 0（死亡）** | **梯度 0.13 ~ 0.5（半速到三分之一速）** ← 差别最大 |
| `x < -0.75` | **梯度 0（死亡）** | 梯度**负**、绝对值很小 |
| `x → -∞` | 梯度 0 | 梯度 → 0 |

> **ReLU 在负半轴是「一刀切」；GELU 是「渐变」——负区间有个区段梯度相当可观，再往左才逐渐衰减。**
> 它没有**彻底解决**梯度消失（远负区照样趋 0），但把「硬截止」换成了「软衰减」。

**「负数可以参与计算」其实是两件事**：

| 层面 | 含义 | 数值证据 |
|---|---|---|
| **前向** | 负输入**不被硬压成 0**，小负值能通过 | GELU(−1) = −0.159，最小值 ≈ **−0.17** |
| **反向** | 负输入区域有**非零梯度** | `(-0.75, 0)` 区间 0.13~0.5 |

ReLU 是**两层都断**；GELU 是**两层都通**。

**「前向保留负值」也有意义**：GELU 允许神经元表达「温和的抑制」——不是「关掉」，而是「往负方向推一点」。**ReLU 只有「开」和「关」两档。**

**演化上的顺带一提**：

| 激活函数 | 定义 | 用在哪 |
|---|---|---|
| ReLU | $\max(0,x)$ | 原始 Transformer 之前的主流 |
| **GELU** | $x\Phi(x)$ | **GPT-2、BERT** ← 书里用的 |
| SiLU / Swish | $x\,\sigma(x)$ | **Llama、PaLM 的 SwiGLU** 里用的 |

SiLU 形状和 GELU 非常像（光滑、有小的负值区），而且算起来更便宜（只要一个 sigmoid，不用 erf）。**所以「远离 ReLU」这个方向是被广泛采纳的。**

---

## 9. 工程与环境细节

### Q39. matplotlib 要用 `uv add` 装吗？

**是的，而且用 `uv add` 是对的**——那个目录**确实是 uv 项目**（有 `pyproject.toml` + `uv.lock`）。

```toml
dependencies = [
    "numpy>=2.5.3",
    "tiktoken>=0.14.0",
    "torch>=2.14.0",
]
```

**命令（必须在项目目录里执行）**：

```bash
cd /Users/lv/lv_repo/lv_llms
uv add matplotlib
```

或者不切目录：

```bash
uv add --project /Users/lv/lv_repo/lv_llms matplotlib
```

**`uv add` 会一次做三件事**：

| 动作 | 结果 |
|---|---|
| ① 写入 `pyproject.toml` | `dependencies` 里多出 `"matplotlib>=3.x"` |
| ② 更新 `uv.lock` | 锁定精确版本，保证可复现 |
| ③ 安装到 `.venv` | 立刻可用 |

**三种装法对比**：

| 命令 | 改 `pyproject.toml`？ | 适用场景 |
|---|---|---|
| **`uv add matplotlib`** | ✅ 会 | **正式依赖** ← 你的情况 |
| `uv run --with matplotlib ch04.py` | ❌ 不会 | 临时试一下 |
| `uv pip install matplotlib` | ❌ 不会 | 老式 pip 兼容模式 |

**一个坑：别手动用 venv 里的 pip 装**

```bash
.venv/bin/pip install matplotlib      # ❌ 不在 uv.lock 里
```

下次 `uv sync` 会把环境**对齐到 lockfile 的状态**——不在 lock 里的包**会被卸载**。表现就是「昨天还能跑，今天就 ImportError」。

> **规则：这个项目里只用 `uv add` 加依赖，让 uv 管环境。**

**运行命令的建议**：

```bash
# 现在（PyCharm 生成的，能跑但绕）
uv run /Users/lv/lv_repo/lv_llms/.venv/bin/python /Users/lv/lv_repo/lv_llms/ch04.py

# 更干净（在项目目录里）
uv run ch04.py
uv run python ch04.py
```

`uv run` 会**先按 lockfile 同步环境**再执行。显式写死 venv 里 python 的路径等于绕过了这层保证。

**Mac 上的小提示**：如果 `plt.show()` 不弹窗：

```python
import matplotlib
matplotlib.use("MacOSX")     # 显式指定 Mac 后端

# 或者干脆存成图片（推荐，方便贴进笔记）
plt.savefig("gelu.png", dpi=150)
```

### Q40. ReLU 的图在 x=0 处 y 不是 0

**原因：书里是 `torch.linspace(-3, 3, 100)`，用了 100 个点；这里用了 10 个点。**

`10` 个点的 x 列表里**根本没有 0**：

$$\text{step} = \frac{3-(-3)}{10-1} = 0.6667$$

```
x = [-3.0000, -2.3333, -1.6667, -1.0000, -0.3333,  0.3333,  1.0000,  1.6667,  2.3333,  3.0000]
                  ↑ 注意：0 不在里面，中间这两点是 -0.3333 和 +0.3333
```

```
relu(-0.3333) = 0.0000        ← 精确的 0
relu(+0.3333) = 0.3333
```

**matplotlib 把相邻的两个采样点用一条直线连起来**，那条线在 `x=0` 处的高度是：

$$y = 0 + (0 - (-0.3333)) \times \frac{0.3333}{0.3333 - (-0.3333)} = 0.3333 \times 0.5 = \mathbf{0.1667}$$

**所以图上 x=0 处显示 ≈0.167，而不是 0。**

**ReLU 本身完全正确**：

```python
print(torch.relu(torch.tensor(0.0)))       # tensor(0.)   ← 0 处也是精确 0
print(y_relu)
# tensor([0., 0., 0., 0., 0., 0.3333, 1., 1.6667, 2.3333, 3.])
#                 ↑ 全是精确的 0
```

**修法**：

```python
# 方案 A（推荐，和书一致）
x = torch.linspace(-3, 3, 100)      # 10 → 100

# 方案 B（更精确）：让 0 恰好落在采样点上
x = torch.linspace(-3, 3, 13)       # step = 0.5，正好包含 0

# 方案 C：手动把 0 塞进 x 里
x = torch.cat([torch.linspace(-3, 0, 51), torch.linspace(0, 3, 51)]).unique()
```

**通用教训**：

> **图 = 采样 + 连线，只在采样点上准确。** 点与点之间是**直线插值**——如果函数的拐点、尖峰、突变落在两个采样点之间，图就会失真。

| 函数类型 | 采样不够时的问题 |
|---|---|
| 平滑曲线（GELU、tanh） | 看起来有点「折线感」，误差小 |
| **有尖角的（ReLU）** | **拐点被抹平** ← 你遇到的 |
| 有突变的（阶跃） | 完全画不出来 |

---

## 10. 残差连接与 TransformerBlock（4.4 / 4.5）

### Q41. `nn.Sequential`、`nn.ModuleList`、`nn.Linear` 分别是什么？

**先把 `nn` 家族分三类**：

| 类别 | 例子 | 有参数吗 |
|---|---|---|
| **有参数的层** | `nn.Linear`、`nn.Embedding`、`nn.LayerNorm` | ✅ 训练对象 |
| **无参数的层** | `nn.GELU`、`nn.ReLU`、`nn.Dropout` | ❌ 纯计算 |
| **容器** | `nn.Sequential`、`nn.ModuleList` | ❌ 本身没有，装的是别人的 |

**`nn.Module`：所有零件的统一接口**

```python
class MyLayer(nn.Module):
    def __init__(self):        # ① 声明参数/子层
        super().__init__()
    def forward(self, x):      # ② 写计算
        ...
```

继承它自动获得：

| 能力 | 说明 |
|---|---|
| `model(x)` 能调用 | `__call__` → 自动转发到 `forward` |
| `.parameters()` | 收集所有参数给优化器 |
| `.to(device)` | 一次性搬运 |
| `.state_dict()` | 保存 / 加载 |
| `.train()` / `.eval()` | 切换模式（dropout 靠它） |

**`nn.Linear(in_features, out_features)`：一个矩阵 + 一个偏置**

```python
lin = nn.Linear(6, 4)
lin.weight.shape    # (4, 6)   ← 注意是 (out, in)，反的
lin.bias.shape      # (4,)
```

$$y = xW^{\top} + b$$

**只在最后一维上运算，前面的维原样保留**：

```python
x = torch.randn(2, 3, 6)      # (B, T, 6)
lin(x).shape                  # (2, 3, 4)   ← 只有最后的 6 变成 4
```

参数量 = `in × out + out`（bias 可用 `bias=False` 关掉）

**`nn.Sequential`：打包器（流水线）**

```python
block = nn.Sequential(nn.Linear(6, 4), nn.GELU())
```

**完全等价于手写**：

```python
def forward(self, x):
    x = self[0](x)      # Linear
    x = self[1](x)      # GELU
    return x
```

- 可以用索引取层：`block[0]` 就是那个 `Linear`
- **它本身没有参数**，参数量是里面各层的总和
- **顺序固定，不支持条件分支**

**`nn.ModuleList`：能被 PyTorch 认出来的列表**

⚠️ **不能用 Python 的普通 list 装模块**：

```python
# ❌ 普通 list
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4), nn.Linear(4, 4)]

print(len(list(Bad().parameters())))     # 0    ← 参数全丢了！
print(Bad().state_dict())                # OrderedDict()  ← 空的
```

```python
# ✅ ModuleList
class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

print(len(list(Good().parameters())))    # 4    ← 2 weight + 2 bias
print(list(Good().state_dict().keys()))
# ['layers.0.weight', 'layers.0.bias', 'layers.1.weight', 'layers.1.bias']
```

**后果很严重**：用普通 list，这些层**不会被训练**（优化器看不到）、`.to(device)` 不搬、`state_dict` 存不下来——**而且不报错**，只是模型"学不动"。

（和 `nn.Parameter` 是同一个机制：**PyTorch 只认它看得见的东西**。）

**`Sequential` vs `ModuleList` 怎么选**：

| | `nn.Sequential` | `nn.ModuleList` |
|---|---|---|
| 自动串联 | ✅ 数据依次流过 | ❌ 要自己写 for 循环 |
| 能直接调用 | `seq(x)` | 不行 |
| 支持条件 / 跳过 | ❌ | ✅ |

**`ExampleDeepNeuralNetwork` 为什么必须用 `ModuleList`？** 因为它要在循环里做**条件判断**：

```python
for layer in self.layers:
    layer_output = layer(x)
    if self.use_shortcut and x.shape == layer_output.shape:   # ← 条件分支
        x = x + layer_output
    else:
        x = layer_output
```

**那个形状检查是必须的**：`layer_sizes = [3,3,3,3,3,1]` 里最后一层是 `3 → 1`，形状从 `(1,3)` 变成 `(1,1)`，**加不上去**，只能放弃残差。

### Q42. 矩阵乘 `(2,3,6) @ (6,4)` → `(2,3,4)`

```
    (2, 3, 6)
           ↕  6 = 6 配对 → 消掉
    (      6, 4)
    ─────────────
    (2, 3, 4)
```

**只有最后两维参与矩阵乘**，等价于 `2×3 = 6` 个独立运算：

```python
for b in range(2):
    for t in range(3):
        out[b, t] = x[b, t] @ W          # (6,) @ (6,4) → (4,)
```

**⚠️ 但 `nn.Linear(6, 4)` 存的参数是 `(4, 6)`**，所以内部实际算的是 `x @ W.T`：

```
x:        (2, 3, 6)
W.T:      (      6, 4)     ← (4,6) 转置而来
──────────────────────
x @ W.T:  (2, 3, 4)
```

```python
lin = nn.Linear(6, 4)
x = torch.randn(2, 3, 6)
print(lin.weight.shape)          # (4, 6)
print(lin(x).shape)              # (2, 3, 4)
print(torch.allclose(lin(x), x @ lin.weight.T + lin.bias))          # True
print(torch.allclose(lin(x), F.linear(x, lin.weight, lin.bias)))    # True
```

### Q43. ⚠️ TransformerBlock 里为什么有**两个** LayerNorm？

**因为一个 block 里有两个独立的子层，一个 LayerNorm 管一个。**

```python
self.att = MultiHeadAttention(...)      # 子层 1：跨位置
self.ff = FeedForward(cfg)              # 子层 2：逐位置
self.norm1 = LayerNorm(cfg["emb_dim"])  # ← 管子层 1
self.norm2 = LayerNorm(cfg["emb_dim"])  # ← 管子层 2（独立参数，不共享）
```

**根本原因：残差相加会改变尺度**

```python
x = torch.randn(2, 4, 8)            # 已经归一化：均值≈0，方差≈1
f = torch.randn(2, 4, 8) * 0.5      # 子层输出，方差≈0.25（示意）

y = x + f
print(y.mean(-1))    # ≈ 0      ← 均值【保持】（0 + 0 = 0）
print(y.var(-1))     # ≈ 1.25   ← 方差【累加变大】
```

$$\text{Var}(x + f) = \text{Var}(x) + \text{Var}(f)$$

**只要相加，尺度就涨。** 一个 block 加两次，12 层共 **24 次**。粗算（设子层输出方差是输入的 0.25 倍）：

$$1.25^{24} \approx 212$$

**不重新归一化，方差会涨两个数量级** → softmax 饱和 → 梯度消失 → 学不动。

**图示：两条残差干道 + 两条归一化支路**

```
      x ──────────────────────────────┐   ← 残差干道（不归一化）
      │                               │
   norm1  ← 归一化【只在这条支路上】   │
      │                               │
    att                               │
      │                               │
   dropout                            │
      │                               │
      └──────────► (+) ◄──────────────┘
                    │
      x' ───────────┼───────────────┐   ← 新的残差干道
      │                            │
   norm2                           │
      │                            │
     ff                            │
      │                            │
   dropout                         │
      │                            │
      └─────────► (+) ◄────────────┘
                   │
                  x''
```

**关键：`shortcut = x` 存的是【归一化之前】的 x**

```python
shortcut = x          # ← 存的是【原始、未归一化】的 x
x = self.norm1(x)     # 归一化只作用于"送进子层的那条支路"
x = self.att(x)
x = x + shortcut      # ← 加回去的是原始 x
```

**归一化永远不动残差干道。**

**数量公式**：`2 × n_layers + 1 = 25`

| 问题 | 答案 |
|---|---|
| 为什么是 25 个？ | `2 × 12 + 1`（每 block 两个，末尾补一个） |
| 为什么还要 `final_norm`？ | **每个 block 的出口是「残差和」，从未被归一化**；堆完 12 层 x 仍是漂移的，而 `out_head` 是线性层，尺度大会出问题 |

**换成 Post-LN 也还是两个**（原始 Transformer 的方案）：

```python
# Pre-LN（书里用的）
x = x + att(norm1(x))
x = x + ff(norm2(x))

# Post-LN（原始 Transformer）
x = norm1(x + att(x))
x = norm2(x + ff(x))
```

> **LayerNorm 的个数由「子层个数」决定，不由归一化方案决定。**

**顺一个措辞修正**：**幂等是「性质」，不是「目的」**。

| | 是什么 |
|---|---|
| **目的** | 把子层的输入拉回「均值 0、方差 1」的标准尺度 |
| **幂等** | 套一遍和套两遍结果几乎一样 ← **性质** |

**幂等的价值**：它保证"反复归一化"是**安全**的。如果 LayerNorm 像 softmax 那样不幂等（越套越平），25 次调用会层层衰减，**根本没法用**。

**所以幂等不是目的，而是 LayerNorm「能出现在每一层」的前提条件。**

（提醒：LayerNorm 的**输出**因为有 `scale`/`shift`，通常**已经不是**均值 0 方差 1——只有中间量 `norm_x` 是。）

### Q44. `self.drop_shortcut` **不是**快捷连接，它是 dropout

**判断正确。真正的快捷连接是这两行**：

```python
shortcut = x          # ① 把 x 存起来（这才是"捷径"）
x = self.att(x)
x = self.drop_shortcut(x)
x = x + shortcut      # ② 加回去（这才是残差连接）
```

**名字是「动作 + 位置」格式**：

| 名字 | 动作 | 位置 |
|---|---|---|
| `drop_emb` | drop | **embedding 的输出**上 |
| **`drop_shortcut`** | **drop** | **残差分支上**（即将被加回主干之前） |
| `att.dropout` | drop | **注意力权重**上 |

**`shortcut` 描述的是「它站在哪里」，不是「它是什么」。**

同名对照：**GPT-2 原生代码里叫 `resid_dropout`（`resid_pdrop=0.1`）**——`resid_` 和 `shortcut` 都指「残差分支」。

**书里三处 dropout 的完整对照**：

| 书里的名字 | GPT-2 配置名 | 作用对象 | 作用的形状 |
|---|---|---|---|
| `drop_emb` | `embd_pdrop` | 嵌入输出 | `(B, T, 768)` |
| `att` 里的 `self.dropout` | `attn_pdrop` | **注意力权重** | `(B, H, T, T)` |
| **`drop_shortcut`** | `resid_pdrop` | **残差分支输出** | `(B, T, 768)` |

**注意第二行**：第三章那个 dropout 作用在**注意力权重矩阵**上（"哪个位置注意哪个位置"），**不是 token 向量**。形状上 `drop_shortcut` 和 `drop_emb` 才是同一类。

**⚠️ 顺序不能错：dropout 必须在相加【之前】**

```python
# ✅ 书里的写法：只 drop 支路
x = self.drop_shortcut(x)     # 先 drop
x = x + shortcut              # 再相加

# ❌ 如果反过来：连残差干道一起挖坑
x = x + shortcut
x = self.drop_shortcut(x)     # 主干也被随机置零了！
```

**原因**：残差的全部意义是「**让原始 x 原封不动地传下去**」——这是梯度的高速公路。放在相加之后，就会随机把这条公路上的元素也挖掉。

```
❌ 相加后再 drop：
   shortcut ──────┐
                  ├─► (+) ─► drop ─► x     ← 干道被随机破坏
   x ─► att ──────┘

✅ 只 drop 支路：
   shortcut ──────────────────────┐
                                  ├─► (+) ─► x     ← 干道完好无损
   x ─► att ─► drop_shortcut ─────┘
```

**呼应 Q43**：**归一化和 dropout 都只作用于「支路」，残差干道永远保持原始状态。**

**验证**：

```python
block = model.trf_blocks[0]
print(block.drop_shortcut)                        # Dropout(p=0.1, inplace=False)
print(list(block.drop_shortcut.parameters()))     # []  ← 没有参数，不是层
```

### Q45. 如果 forward 里**不调用** `self.drop_shortcut` 会怎样？

| 情况 | 影响 |
|---|---|
| **形状** | **一点影响都没有**（dropout 本来就不改形状） |
| **代码能不能跑** | 能，直接删掉也不报错 |
| **`eval()` 模式（推理）** | **结果一模一样** ← 这条最容易忽略 |
| **`train()` 模式（训练）** | 少了正则化 → 泛化变差 |

**⚠️ 陷阱**：`eval()` 下 dropout 本来就是恒等映射，所以

```python
model.eval()
model(x).equal(去掉 drop_shortcut 的版本(x))    # True —— 完全一样
```

> **在 `eval()` 下做对比实验，会得出"dropout 没用"的错误结论。** 必须用 `train()` 模式、并且看**验证集**。

**训练时的真实症状**：

| 指标 | 去掉后 |
|---|---|
| **训练 loss** | ⬇️ **更低、降得更快** |
| **验证 loss** | ⬆️ **更高** |
| 训练/验证差距 | 拉大（= 过拟合） |
| 泛化能力 | ⬇️ 变差 |

**⚠️ 这是个假象信号**：去掉 dropout 后训练 loss 变好，看起来"效果更好"，但实际是**在背训练集**。**判断标准永远是验证集，不是训练集。**

**一个会被自动抵消的效应**：dropout 训练时把保留元素乘 `1/(1-p) ≈ 1.111`，去掉后激活值整体小约 11%——**但这个差异会被下一层 LayerNorm 吃掉**（LN 对缩放不变，`LN(5x) = LN(x)`）。所以在这个模型里，dropout 的影响基本只剩"正则化"这一项。

**想去掉的话，改配置更好**：

```python
# ❌ 方案 A：注释掉调用（改了代码结构）
x = self.att(x)
# x = self.drop_shortcut(x)
x = x + shortcut

# ✅ 方案 B：改配置（推荐）
cfg = {**GPT_CONFIG_124M, "drop_rate": 0.0}
```

`nn.Dropout(0.0)` 是合法的恒等映射，不用动结构，还能随时改回来做对比。

**而且只是三处中的一处**：

```python
self.drop_emb                     # ① 嵌入后      ← 还在
self.att.dropout                  # ② 注意力权重上 ← 还在
self.drop_shortcut                # ③ 残差分支上   ← 你问的这处
```

**实践中什么时候真会设 0**：

| 场景 | 怎么办 |
|---|---|
| **预训练**（第五章） | **保留 0.1**，数据量大、训练久，正则化重要 |
| **微调大模型**（第六、七章） | **常设 0**，预训练权重已很稳，dropout 反而破坏已学到的知识 |
| 小数据集从头训 | 更要保留，甚至调大 |

---

## 11. 第四章收尾：实测数据与生成基线

> 本节记录**真实跑出来**的结果，用于交叉验证前面所有推导。

### 11.1 参数量实测：163,009,536

```python
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
print(sum(p.numel() for p in model.parameters()))
# 163,009,536
```

**完整分解**：

| 部分 | 计算 | 参数量 |
|---|---|---|
| `tok_emb` | 50257 × 768 | 38,597,376 |
| `pos_emb` | 1024 × 768 | 786,432 |
| **12 × TransformerBlock** | 每层 7,085,568 | **85,026,816** |
| `final_norm` | 768 × 2 | 1,536 |
| `out_head` | 50257 × 768（`bias=False`） | 38,597,376 |
| **合计** | | **163,009,536** ✅ |

**单个 `TransformerBlock` 的 7,085,568 再拆一层**：

| 子模块 | 计算 | 参数量 |
|---|---|---|
| `W_query` / `W_key` / `W_value` | 3 × 768×768 | 1,769,472 |
| `out_proj` | 768×768 + 768 | 590,592 |
| FFN 第 1 层（768→3072） | 768×3072 + 3072 | 2,362,368 |
| FFN 第 2 层（3072→768） | 3072×768 + 768 | 2,360,064 |
| `norm1` + `norm2` | 2 × (768+768) | 3,072 |
| **合计** | | **7,085,568** |

验证：`7,085,568 × 12 = 85,026,816` ✅

**顺便看参数分布**：

| 部分 | 占比 |
|---|---|
| `tok_emb` | 23.7% |
| `out_head` | 23.7% |
| 12 层（attention + FFN） | 52.2% |
| `pos_emb` + `final_norm` | 0.5% |

**两个 embedding 加起来占了 47%**——这就是权重绑定能省下 38.6M 的原因。

### 11.2 124M 是怎么来的（权重绑定）

$$163,009,536 - 38,597,376 = 124,412,160 \approx \mathbf{124M}$$

**GPT-2 论文报的 124M，就是权重绑定之后的数字**：

```python
model.out_head.weight = model.tok_emb.weight      # 共享同一块内存
```

| | 说明 |
|---|---|
| **省参数** | 少 38.6M（占总量 24%） |
| **省显存** | 少约 147 MB（fp32） |
| **效果** | 语言建模任务上通常更好（输入表示和输出模板互相约束） |
| **代价** | 两个方向的梯度会叠加到同一块参数上 |

**注意：书上第 4 章的代码默认【不做】绑定**，所以打出来是 163M，不是 124M。绑定的详细讨论在 5.5 节（加载 GPT-2 权重时）。

### 11.3 生成基线：随机初始化模型的输出

```python
start_context = "Hello, I am"
encoded = tokenizer.encode(start_context)              # [15496, 11, 314, 716]
encoded_tensor = torch.tensor(encoded).unsqueeze(0)    # torch.Size([1, 4])

out = generate_text_simple(
    model=model, idx=encoded_tensor,
    max_new_tokens=6, context_size=GPT_CONFIG_124M["context_length"]
)
print(tokenizer.decode(out.squeeze(0).tolist()))
```

**实测输出**：

```
encoded: [15496, 11, 314, 716]
encoded_tensor.shape: torch.Size([1, 4])
Output: tensor([[15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]])
Output Length: 10
Hello, I am Featureiman Byeswickattribute argue
```

**逐项核对**：

| 项 | 值 | 说明 |
|---|---|---|
| `encoded` | 4 个 ID | `"Hello"` + `","` + `" I"` + `" am"` |
| 输入形状 | `(1, 4)` | `(B=1, T=4)` |
| 输出长度 | **10** | 4（提示词）+ 6（`max_new_tokens`）✅ |
| 输出文字 | `Hello, I am Featureiman Byeswickattribute argue` | 前 4 个 token 原样保留 |

**为什么是胡言乱语？**

**因为参数全是随机数，模型从没训练过。** 整条链路做的是：

```
随机查表 → 随机加位置 → 12 层随机变换 → 随机打分 → argmax 挑一个
```

**这不是 bug，而是书要展示的「训练前的基线」。**

**为什么看起来"像英文单词"？**

**不是模型懂英语，而是词表里大部分 token 本身就是英文 BPE 片段。** `argmax` 在 50257 个候选里随便挑，挑到的恰好长得像词。

（`Byeswickattribute` 其实是 `Byeswick` + `attribute` 两个 token 拼起来的。）

> **输出的"像英语"来自词表的性质，不是来自模型的能力。**

**⚠️ 复现的前提**：必须 `torch.manual_seed(123)`。不设 seed 会得到**另一段**不同的胡言乱语；贪心 `argmax` 本身是确定性的，所以同一 seed + 同一输入 → 输出必然相同。

**📌 建议把这三行存下来**，第五章做对照用。

### 11.4 第五章的对照预告

同一份代码、同一个 prompt、**只有参数不同**：

| 阶段 | `"Hello, I am"` 的输出 |
|---|---|
| **现在（随机权重）** | `Featureiman Byeswickattribute argue`（胡言乱语）← **本节的基线** |
| 从随机权重开始训练若干 epoch 后 | 稍微像样一点（书 5.2） |
| **加载 GPT-2 预训练权重后** | **通顺的英文**（书 5.5） |

> **这就是「训练」的全部意义所在。**

### 11.5 `generate_text_simple` 循环走读

```python
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):                 # ① 循环 6 次
        idx_cond = idx[:, -context_size:]           # ② 截取最近 context_size 个 token
        with torch.no_grad():                       # ③ 不建计算图（只推理）
            logits = model(idx_cond)                # ④ 前向 → (B, T, 50257)
        logits = logits[:, -1, :]                   # ⑤ 只取最后一个位置 → (B, 50257)
        probas = torch.softmax(logits, dim=-1)      # ⑥ softmax（在模型外）
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)   # ⑦ 贪心选一个
        idx = torch.cat((idx, idx_next), dim=1)     # ⑧ 拼到序列末尾
    return idx
```

**四个值得注意的点**：

| 行 | 注意什么 |
|---|---|
| ② `[:, -context_size:]` | **滑动窗口**：序列超过 1024 就丢掉最前面的——这是"上下文长度"在**生成时**的体现 |
| ③ `no_grad()` | 推理不需要梯度，省显存。**但这也意味着这一步不参与训练**（呼应 Q24） |
| ⑥ `softmax` | 在**模型外面**做（呼应 Q29） |
| ⑦ `argmax` | **贪心解码**：永远选最高分，确定性、无随机。**所以这里那步 softmax 其实多余**（`argmax` 对单调函数不变） |

**每生成一个 token 走一遍这个循环 → 6 个新 token → 6 次 forward。**

---

## 12. 盲点清单

> 这些是「自认为懂了但其实是错的」地方，需要定期回炉。

### 🔴 B1：把 softmax 当成了「归一化」，以为它能替代 LayerNorm

**核心区分**：softmax 归的是「**和 = 1**」（概率归一化），LayerNorm 归的是「**均值 0、方差 1**」（数值归一化）——**两个正交的约束**。

| 关键事实 | 说明 |
|---|---|
| **softmax 不幂等** | 反复套 → 收敛到均匀分布，**区分度归零** |
| **LayerNorm 幂等** | 所以能在 12 层里用 25 次 |
| **softmax 与残差不兼容** | 输出全正、总和恒为 1、不可加 → 无法表达「减弱某特征」 |
| **softmax 是竞争性的** | 总和固定 → 特征互相抢配额 |
| **自由度视角** | softmax 只丢「平移」；LayerNorm 把「平移 + 缩放」都丢 |
| **数量与位置** | softmax：1 次，在**模型外面**；LayerNorm：25 次，在**每层内部** |

### 🔴 B2：把「参数形状」当成「输出形状」（踩了三次）

| 错误想法 | 实际 |
|---|---|
| `tok + pos` 是 `(50257, 768)` | 是 `(B, T, 768)` |
| `pos_emb(arange(T))` 是 `(1024, 768, 768)` | 是 `(T, 768)` |
| `out_head(x)` 输出 `(50257, 768)` | 是 `(B, T, 50257)` |

**药方：推形状永远从「输入」出发。**
- `nn.Embedding(n, d)`：输出 = 输入形状 + `(d,)`，**`n` 不进形状**
- `nn.Linear(in, out)`：参数是 **`(out, in)`**，输出把最后一维从 `in` 换成 `out`

### 🟡 B3：把「前向传播」当成「训练」

`x = self.trf_blocks(x)` 只是**用当前参数算一遍**，一行参数都没改。**训练发生在 `forward` 外面的 `loss.backward()` + `optimizer.step()`。**

**药方**：跑完 forward 后比对 `weight` 的克隆 → 永远是 `True`（没变）。

### 🟡 B4：忽略「装饰性代码」

- 跳过 `torch.manual_seed(123)` → 所有数字和书上对不上
- 跳过 `torch.set_printoptions(sci_mode=False)` → `-2.98e-08` 被误认为不是 0
- 把 `effort` 写成 `Effort`（大写 E）→ token 数从 4 变 5 → `torch.stack` 报错

**药方：凡是「你的数字和书上不一样」，第一个怀疑对象就是这几行设置。**

---

## 13. 待办清单

- [x] ~~**#2 LayerNorm**~~ —— 代码、均值/方差、为什么 (0,1)、为什么不能靠 softmax，都过了 ✅
- [x] ~~**#4 残差 + Pre-LN vs Post-LN 的顺序讲究**~~ —— `ModuleList`/`Sequential` 的区别、两个 LayerNorm 的来历、dropout 的位置，都过了 ✅
- [x] ~~**#5 `out_head` 与权重绑定**~~ —— 163,009,536 实测分解 + 124M 的来历，已核对 ✅
- [x] ~~**#6 文本生成**~~ —— `generate_text_simple` 循环走读 + 随机权重基线输出，已实测 ✅
- [ ] **#1 FFN**（4.3，768→3072→768）← 原始动机，已初步覆盖，可继续深挖「键值记忆」视角
- [ ] **#3 GELU**（4.3）—— 已覆盖与 ReLU 的对比，可继续：tanh 近似式、erf 的由来

---

## 第四章完成情况一览

| 内容 | 状态 |
|---|---|
| `nn.Embedding` 是查表不是矩阵乘 | ✅ |
| 广播规则（含多维、含 `@` 的区别） | ✅ |
| `GPTModel.forward` 9 行的形状轨迹 | ✅ |
| 参数形状 vs 激活值（**盲点 B2**） | ✅ |
| LayerNorm 的目的与实现（**盲点 B1**） | ✅ |
| FFN 的 768 → 3072 → 768 | ✅ |
| GELU vs ReLU（含导数实测表） | ✅ |
| 残差连接 + 两个 LayerNorm 的来历 | ✅ |
| dropout 的三个位置与顺序约束 | ✅ |
| 前向传播 ≠ 训练（**盲点 B3**） | ✅ |
| 参数账 163M / 124M | ✅ **实测确认** |
| 文本生成（贪心循环） | ✅ **实测确认** |

---

## 附录：自己动手验证的代码片段

### A. 形状规则

```python
emb = nn.Embedding(100, 8)
print(emb(torch.tensor([3])).shape)              # (1, 8)
print(emb(torch.tensor([[3,5],[7,9]])).shape)    # (2, 2, 8)  ← 100 消失了

lin = nn.Linear(8, 100, bias=False)
print(lin.weight.shape)                          # (100, 8)  ← (out, in)
print(lin(torch.randn(2, 2, 8)).shape)           # (2, 2, 100)
```

### B. 广播

```python
torch.broadcast_shapes((3, 4), (4,))       # (3, 4)
torch.broadcast_shapes((3, 4), (3, 1))     # (3, 4)
torch.broadcast_shapes((3, 4), (3,))       # 报错

# 3D「一叠纸」视角
A = torch.randn(2, 3, 4); b = torch.randn(4)
torch.allclose(A + b, (A.reshape(6, 4) + b).reshape(2, 3, 4))   # True
```

### C. 参数 vs 激活值

```python
torch.manual_seed(0)
model = GPTModel(GPT_CONFIG_124M)

print(model.tok_emb.weight.shape)          # (50257, 768)  参数
print(model.out_head.weight.shape)         # (50257, 768)  参数
print(model(torch.randint(0, 50257, (2,4))).shape)   # (2, 4, 50257)  激活值
```

### D. 参数不会因 forward 而改变

```python
model.train()
w_before = model.tok_emb.weight.detach().clone()
_ = model(torch.randint(0, 50257, (2, 4)))
print(torch.equal(model.tok_emb.weight, w_before))      # True
```

### E. dropout 是逐元素的

```python
d = nn.Dropout(0.1); d.train()
y = d(torch.ones(2, 3, 768))
print((y == 0).sum(-1))              # 每行 ~77 ± 8，各不相同
print((y == 0).all(-1).any())        # False ← 永远没有整行全 0
print(y[y != 0][0])                  # 1.1111 ← 保留的被放大 1/(1-p)
```

### F. LayerNorm 特性

```python
x = torch.tensor([1., 2., 3., 10.])
ln = LayerNorm(4)
print(torch.allclose(ln(ln(x)), ln(x), atol=1e-4))       # True  幂等
print(torch.allclose(ln(5*x), ln(x), atol=1e-4))         # True  对缩放不变
print(torch.allclose(ln(x + 100), ln(x), atol=1e-4))     # True  对平移不变
```

### G. 反复 softmax 会死掉

```python
z = torch.tensor([1., 2., 3.])
for i in range(5):
    print(i, z)
    z = torch.softmax(z, dim=-1)
# 4 次之后已经几乎 [1/3, 1/3, 1/3]
```

### H. FFN 去掉 GELU 就塌缩

```python
lin = nn.Sequential(nn.Linear(768, 3072, bias=False),
                    nn.Linear(3072, 768, bias=False))
W = lin[1].weight @ lin[0].weight        # (768, 768)
x = torch.randn(4, 768)
print(torch.allclose(lin(x), x @ W.T))   # True ← 等价于单层线性
```
