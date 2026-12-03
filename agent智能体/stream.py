from langchain.agents import create_agent
from langchain_agent import agent
from langchain_core.tools import tool
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录
load_dotenv(BASE_DIR / ".env")


@tool(description="获取股票价格")
def get_price(name: str) -> str:
    return f"股票{name}的价格是100元。"


@tool(description="获取股票信息")
def get_info(name: str) -> str:
    return f"股票{name}是浙江工业大李冬冬的记忆公司。"


agent = create_agent(
    model=f"openai:{os.getenv('OPENAI_MODEL_NAME')}",
    tools=[get_price, get_info],
    system_prompt="你是一个智能助手，能够根据用户的问题检索相关信息并提供简洁、专业的回答。",
)
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "股票浙江工业大李冬冬的价格是多少"}]},
    stream_mode="values",
):
    latest_message=chunk['messages'][-1]
    if latest_message.content:
        print(type(latest_message).__name__, latest_message.content)
    try:
        if latest_message.tool_calls:
            print(f"工具调用: {[tc['name'] for tc in latest_message.tool_calls]}")
    except AttributeError as e:
        pass
