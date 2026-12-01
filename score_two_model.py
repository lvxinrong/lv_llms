import json
from generate_model_scores_py import score_entries

# for name in ["qwen-base", "qwen-sft"]:
#     data = json.load(open(f"{name}-with-response.json", encoding="utf-8"))
#     score_entries(data, save_path=f"{name}-scores.json")
#     print("done:", name)

data = json.load(open("qwen-sft-lr1e4_ep1_r8-with-response.json", encoding="utf-8"))
score_entries(data, save_path="qwen-sft-lr1e4_ep1_r8-scores-semantic.json")