from langchain.agents import create_agent
from langchain_agent import agent
from langchain_core.tools import tool
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录
load_dotenv(BASE_DIR / ".env")

# 系统提示词放在外部 Markdown 文件里，改提示词不用改代码
PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "react_system_prompt.md"
system_prompt = PROMPT_FILE.read_text(encoding="utf-8")


@tool(description="获取体重，返回值是整数，单位是kg")
def get_weight() -> int:
    return 70  # 示例返回值


@tool(description="获取身高，返回值是整数，单位是cm")
def get_height() -> int:
    return 170  # 示例返回值


agent = create_agent(
    model=f"openai:{os.getenv('OPENAI_MODEL_NAME')}",
    tools=[get_weight, get_height],
    system_prompt=system_prompt,
)
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "计算我的BMI"}]},
    stream_mode="values",
):
    latest_message = chunk["messages"][-1]
    if latest_message.content:
        print(type(latest_message).__name__, latest_message.content)
    try:
        if latest_message.tool_calls:
            print(f"工具调用: {[tc['name'] for tc in latest_message.tool_calls]}")
    except AttributeError as e:
        pass