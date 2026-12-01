# 运行（在项目根目录）：uv run streamlit run app_file_uploader.py
import time
import streamlit as st
from ragdata.knowledge_base import KnowledgeBaseService

# Streamlit 的机制：页面元素一发生变化，整个脚本会从头重新执行一遍


# 知识库服务整个进程只创建一次：@st.cache_resource 是进程级全局缓存，
# 所有会话/标签页/每次 rerun 共享同一个实例（底层只有一个 Chroma 客户端），
# 并发首次创建会被 Streamlit 内部的锁串行化；同时也避免每次重跑都重新加载
# embedding 模型，以及同一进程里反复创建 Chroma 客户端触发共享 System 竞态。
@st.cache_resource
def get_kb_service() -> KnowledgeBaseService:
    return KnowledgeBaseService()


# 页面大标题
st.title("文件知识库更新服务")

# 文件上传组件：只允许 .txt / .md，一次只能传一个
uploader_file = st.file_uploader(
    "请上传文件",
    type=['txt', 'md','doc'],       # 限定文件上传的扩展名
    accept_multiple_files=False     # 仅接受一个文件的上传
)

service = get_kb_service()

# 用户还没上传文件时，uploader_file 是 None，跳过下面的处理
if uploader_file is not None:
    # 读取文件的基本信息
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size / 1024 # 字节换算成 KB
    st.subheader(f"文件名{file_name}")
    st.write(f"格式{file_type}|大小{file_size:.2f}KB")

    # 把上传的字节内容按 UTF-8 解码成文本
    text = uploader_file.getvalue().decode("utf-8")

    # 显示转圈提示，避免处理期间页面看起来没反应
    with st.spinner("载入知识库中...."):
        time.sleep(1)  # 模拟处理耗时，实际项目可以去掉
        # 调用知识库服务：切分 -> 向量化 -> 写入 Chroma
        result = service.upload_by_str(text, file_name)
        st.write(result)