import os
from pathlib import Path

from dotenv import load_dotenv

# 从项目根目录的 .env 读取密钥，和当前工作目录无关
BASE_DIR = Path(__file__).resolve().parent.parent   # 项目根目录
PACKAGE_DIR = Path(__file__).resolve().parent       # ragdata 目录
load_dotenv(BASE_DIR / ".env")

# 用绝对路径，避免从不同工作目录启动时读写到不同的库
md5_path=str(PACKAGE_DIR / "md5.text")
collection_name="rag"
persist_directory=str(PACKAGE_DIR / "chroma_db")
chunk_size=400
chunk_overlap=50
separators = ["\n\n", "\n", "。", "；", "！", "？", "，", " "]
max_split_char_number=1000

similarity_threshold=1 #检索返回匹配的文档数量
score_threshold=0.35 #相似度低于该值的片段会被过滤掉
embedding_model_name="BAAI/bge-small-zh-v1.5" #本地中文embedding模型
chat_model_name="deepseek-v4.1-flash" #聊天模型
chat_base_url=os.getenv("OPENAI_BASE_URL", "")
chat_api_key=os.getenv("OPENAI_API_KEY", "")
session_config = {
        "configurable": {"session_id": "user_001"},
    }