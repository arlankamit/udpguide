from openai import OpenAI
import os

client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("OPENAI_API_KEY", "ollama")
)

resp = client.chat.completions.create(
    model=os.getenv("OPENAI_MODEL", "qwen2:7b-instruct"),
    messages=[{"role":"user","content":"Скажи привет по-русски"}]
)
print(resp.choices[0].message.content)
