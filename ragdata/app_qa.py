import streamlit as st
from ragdata.rag import RagService
from ragdata import config_data as config


# 整个 Streamlit 进程只创建一个 RagService（底层只有一个 Chroma 客户端）。
# @st.cache_resource 是进程级全局缓存：所有会话、标签页、每次 rerun 都共享同一个实例；
# 冷启动时多个会话并发请求也会被 Streamlit 内部的锁串行化，只会真正构造一次。
# 不要改回「模块顶层 RagService() + session_state 再建一个」：那样每次交互都会新建
# Chroma 客户端，并发创建/失败释放时 chromadb 会出现 KeyError: '<persist_directory>'。
@st.cache_resource
def get_rag_service() -> RagService:
    return RagService()


# 标题
st.title("智能客服")
st.divider()  # 分割符

# 全进程唯一实例；不要再在模块顶层或 session_state 里重复创建
rag_service = get_rag_service()

if "message" not in st.session_state:
    st.session_state["message"] = [{"role": "assistant", "content": "您好，我是智能客服，请问有什么可以帮您？"}]

# 渲染全部历史消息（用户和助手都要显示，否则重跑后用户消息会消失）
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# 在页面最下方输入用户输入栏
prompt = st.chat_input("请输入问题")
if prompt:
    # 显示用户输入
    st.chat_message("user").write(prompt)

    st.session_state["message"].append({"role": "user", "content": prompt})

    ai_res_list = []  # 用于缓存流式输出的每一段，最后拼接成完整字符串
    # 显示AI回复
    with st.spinner("AI正在思考中..."):
        res_stream = rag_service.chain.stream({"question": prompt}, config=config.session_config)
        def capture(generator,cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                yield chunk

        # write_stream 会把流式输出渲染到页面，并返回拼接好的完整字符串
        res = st.chat_message("assistant").write_stream(capture(res_stream,ai_res_list))
        st.session_state["message"].append({"role": "assistant", "content": "".join(ai_res_list)})