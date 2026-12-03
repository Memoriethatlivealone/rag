import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool

# 从项目根目录的 .env 读取密钥，和当前工作目录无关
BASE_DIR = Path(__file__).resolve().parent.parent   # 项目根目录
load_dotenv(BASE_DIR / ".env")

@tool
def get_weather() -> str:
    """查询明天的天气信息。"""
    return "明天深圳的天气是晴天，最高气温30°C，最低气温25°C。"

agent = create_agent(
    model=f"openai:{os.getenv('OPENAI_MODEL_NAME')}",
    tools=[get_weather],
    system_prompt="你是一个智能助手，能够根据用户的问题检索相关信息并提供简洁、专业的回答。",
)
res=agent.invoke({"messages": [{"role": "user", "content": "明天深圳的天气怎么样"}]})
for message in res["messages"]:
    # print(message.content)
    # message.pretty_print()
    print(type(message).__name__, message.content)