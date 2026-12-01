import json, string
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

def norm(s):
    s = s.lower().strip().translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())

d = json.load(open("qwen-sft-lr1e4_ep1_r8-with-response.json", encoding="utf-8"))
em = sum(1 for e in d if norm(e["model_response"]) == norm(e["output"]))
tl = [len(tok.encode(e["model_response"])) for e in d]
print(f"exact={100*em/len(d):.1f}%  平均长度={sum(tl)/len(tl):.1f} token  截断={sum(t>=128 for t in tl)}")

# 直接看 8 条关键样本有没有退化
keys = ["carbon dioxide", "boiling point of sulfur", "type of sentence",
        "I am lost", "see you later", "Pick out the adjective", "elucidate", "irony"]
for e in d:
    if any(k.lower() in e["instruction"].lower() for k in keys):
        print(f"  {e['instruction'][:45]:45s} -> {e['model_response'][:60]!r}")