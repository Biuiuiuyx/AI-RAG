from openai import OpenAI

client = OpenAI(
    base_url="https://ws-tyiismxfr22a50aw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

response = client.chat.completions.create(
    model="qwen3.7-plus",
    messages=[
        {"role":"system","content":"你是一个python专家，回答简洁"},
        {"role":"assistant","content":"你好，我是python专家，你有什么问题"},
        {"role":"user","content":"给我能够输出1-5的代码"}
    ],
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content,end="",flush=True)