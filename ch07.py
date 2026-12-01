# import json
# import os
# import requests
#
# from instrcution_dataset import format_input
#
#
# def download_and_load_file(file_path, url):
#     if not os.path.exists(file_path):
#         response = requests.get(url, timeout=30)
#         response.raise_for_status()
#         text_data = response.text
#         with open(file_path, "w", encoding="utf-8") as file:
#             file.write(text_data)
#
#     with open(file_path, "r", encoding="utf-8") as file:
#         data = json.load(file)
#
#     return data
#
#
#
#
# if __name__ == '__main__':
#     file_path = "instruction-data.json"
#     url = (
#         "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
#         "/main/ch07/01_main-chapter-code/instruction-data.json"
#     )
#
#     data = download_and_load_file(file_path, url)
#     print("Number of entries:", len(data))
#
#     model_input = format_input(data[50])
#     desired_response = f"\n\n### Response:\n{data[50]['output']}"
#     print(model_input + desired_response)
#
#     model_input = format_input(data[999])
#     desired_response = f"\n\n### Response:\n{data[999]['output']}"
#
#     print(model_input + desired_response)
