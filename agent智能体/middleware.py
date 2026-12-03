from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    after_agent,
    after_model,
    before_agent,
    before_model,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.tools import tool
import os
from pathlib import Path
from dotenv import load_dotenv
from langgraph.runtime import Runtime

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录
load_dotenv(BASE_DIR / ".env")


@tool(description="查询天气,传入城市名称字符串，返回字符串天气信息")
def get_weather(city: str) -> str:
    return f"{city}的天气是晴天"

"""
1、agent执行前
2、agent执行后
3、model执行前
4、model执行后
5、tool执行前
6、模型执行中

"""


@before_agent
def log_before_agent(state: AgentState, runtime: Runtime) -> None:
    print(f"Before agent execution，并附带{len(state['messages'])}条消息")
    # print("Agent state:", state)


@after_agent
def log_after_agent(state: AgentState, runtime: Runtime) -> None:
    print(f"After agent execution，并附带{len(state['messages'])}条消息")
    # print("Agent state:", state)


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    print(f"Before model execution，并附带{len(state['messages'])}条消息")
    # print("Agent state:", state)


@after_model
def log_after_model(state: AgentState, runtime: Runtime) -> None:
    print(f"After model execution，并附带{len(state['messages'])}条消息")
    # print("Agent state:", state)


@wrap_model_call
def model_call_hook(request, handler):
    print("模型调用啦")
    return handler(request)


@wrap_tool_call
def monitor_tool(request, handler):
    print(f"工具执行：{request.tool_call['name']}")
    print(f"工具参数：{request.tool_call['args']}")  # 监控参数
    return handler(request)


agent = create_agent(
    model=f"openai:{os.getenv('OPENAI_MODEL_NAME')}",
    tools=[get_weather],
    middleware=[
        log_before_agent,
        log_after_agent,
        log_before_model,
        log_after_model,
        model_call_hook,
        monitor_tool,
    ],
)

result = agent.invoke({"messages": [{"role": "user", "content": "汤阴天气怎么样？如何穿衣"}]})
print("最终回答：", result["messages"][-1].content)