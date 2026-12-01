import json
import re

from tqdm import tqdm
from openai import OpenAI
from instrcution_dataset import format_input

client = OpenAI(
    api_key="sk-94ca98122ff648d69e2f6eb8090db24b",
    base_url="https://api.deepseek.com",     # 注意不要带 /chat/completions
)

def dump_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def score_entries(json_data, json_key="model_response",
                  save_path="instruction-data-with-scores.json",
                  flush_every=10):
    for i, entry in enumerate(tqdm(json_data, desc="Scoring entries"), 1):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )

        result = query_deepseek_model(prompt)

        entry["judge"] = result                                  # 完整原始信息
        entry["judge_raw"] = result["content"]                   # 原始回复文本
        entry["score"] = parse_score(result["content"])          # 解析后的分数

        if entry["score"] is None:
            print(f"[{i}] 解析失败，原始回复: {result['content']!r}")

        if i % flush_every == 0:      # 每 10 条存一次，中途崩了不用重跑
            dump_json(json_data, save_path)

    dump_json(json_data, save_path)
    return json_data


def query_deepseek_model(prompt):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=16,
    )
    choice = resp.choices[0]
    usage = resp.usage
    return {
        "content": choice.message.content,          # 原样返回，不做任何处理
        "finish_reason": choice.finish_reason,      # stop / length
        "model": resp.model,
        "usage": {
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
        },
    }

def parse_score(text):
    """把模型回复解析成 0-100 的整数；解析不出来返回 None。"""
    if not text:
        return None
    match = re.search(r"-?\d+", text)
    if not match:
        return None
    return max(0, min(100, int(match.group())))


if __name__ == '__main__':
    with open("instruction-data-with-response.json", "r", encoding="utf-8") as f:
        json_data = json.load(f)

    data = score_entries(json_data)
    with open("instruction-data-with-scores.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    data = json.load(open("instruction-data-with-scores.json", encoding="utf-8"))
    scored = [e for e in data if isinstance(e.get("score"), int)]
    scores = sorted(e["score"] for e in scored)

    print(f"有效打分 {len(scored)}/{len(data)}  |  "
          f"mean={sum(scores) / len(scores):.1f}  median={scores[len(scores) // 2]}  "
          f"min={scores[0]}  max={scores[-1]}  "
          f"p10={scores[int(.1 * len(scores))]}  p90={scores[int(.9 * len(scores))]}")

    for lo, hi in [(0, 0), (1, 20), (21, 40), (41, 60), (61, 80), (81, 100)]:
        n = sum(1 for s in scores if lo <= s <= hi)
        print(f"{lo:3d}-{hi:3d}: {n:3d}  {'█' * int(60 * n / len(scores))}")

