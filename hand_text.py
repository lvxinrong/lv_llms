# calc_loss_batch，先想逻辑再写：
#
# 1.
# 数据和模型要在同一个设备上（想想
# MPS
# 的报错）
# 2.
# 前向传播，得到
# logits
# 3.
# 512
# 张考卷摊平（logits
# 摊平前两维，targets
# 摊平成一维）
# 4.
# 交叉熵判分

# def calc_loss_batch(inputs, targets, model, device):
#     inputs = inputs.to(device)
#     targets = targets.to(device)
#     logits = model(inputs)
#     loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
#     return loss


#    generate，逻辑骨架（对着你刚考过的 Q4 写）：
#
#    ```
#      循环 max_new_tokens 次：
#          1. 取 idx 的最后 context_size 个 token（超出窗口就截断）
#          2. no_grad 前向 → logits
#          3. 只取最后一个位置（Q5 刚考完：为什么）
#          4. 如果设了 top_k：
#               topk 取出前 k 个值 → 拿到第 k 名的分数作为门槛
#               低于门槛的全部打成 -inf（Q4 刚考完）
#          5. 如果 temperature > 0：
#               logits 除以 T → softmax → multinomial 抽一个
#             否则：
#               直接 argmax
#          6. 如果抽到 eos 就停
#          7. 把新 token 拼到 idx 后面，进下一轮

def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k = None, eos_id = None):
    for _ in range(max_new_tokens):
        idx_con = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_con)
        logits = logits[:, -1, :]
        if top_k is not None:
            top_logits = torch.topk(logits, k=top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        if temperature > 0:
            logits = logits / temperature
            probas = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probas, num_samples=1)
        else:
            idx_next = torch.argmax(probas, dim=-1, keepdim=True)

        if idx_next == eos_id:
            break
        idx = torch.cat((idx, idx_next))

    return idx
