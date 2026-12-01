"""知识库：负责把文本切分、向量化后写入 Chroma。"""

import hashlib
import os

# 国内直连 huggingface.co 容易超时，改用镜像下载模型
# 注意：必须在导入 huggingface 相关库之前设置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from ragdata import config_data as config
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime


def check_md5(md5_str: str) -> bool:
    """检查传入的 md5 字符串是否已经被处理过了"""
    # md5 记录文件不存在：说明还没处理过任何文件，创建空文件并返回 False
    if not os.path.exists(config.md5_path):
        open(config.md5_path, "w", encoding="utf-8").close()
        return False
    
    # 逐行读取记录文件，比对是否已存在相同的 md5
    for line in open(config.md5_path, "r", encoding="utf-8").readlines():
        line = line.strip()  # 去掉每行前后的空格和换行
        if line == md5_str:
            return True
    return False


def save_md5(md5_str: str) -> None:
    """将 md5 字符串追加写入记录文件"""
    # 以追加模式打开，每行一个 md5
    with open(config.md5_path, "a", encoding="utf-8") as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    """把字符串转换成 md5 十六进制字符串"""
    str_bytes = input_str.encode(encoding=encoding)  # ① 文字 → 字节
    md5_obj = hashlib.md5()                          # ② 创建 md5 计算器
    md5_obj.update(str_bytes)                        # ③ 把字节喂给它
    return md5_obj.hexdigest()                       # ④ 输出 32 位十六进制


class KnowledgeBaseService(object):
    def __init__(self):
        # 确保向量库目录存在
        os.makedirs(config.persist_directory, exist_ok=True)

        # 打开/创建 Chroma 集合，并指定 embedding 模型
        self.chroma = Chroma(
            collection_name=config.collection_name,   # 集合名（类似数据库表名）
            # 本地中文 embedding 模型，不需要 API Key
            embedding_function=HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-zh-v1.5",
                model_kwargs={"local_files_only": True},  # 只用本地缓存，避免联网检查卡住
                encode_kwargs={"normalize_embeddings": True},  # 向量归一化
            ),
            persist_directory=config.persist_directory,  # 本地持久化目录
        )
        # 文本切分器：长文本按分隔符切成不超过 chunk_size 的片段
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,        # 每片最大字符数
            chunk_overlap=config.chunk_overlap,  # 相邻片段的重叠字符数
            separators=config.separators,        # 尝试切分的分隔符（按顺序）
            length_function=len,                 # 用字符数估算长度
        )

    def upload_by_str(self, data: str, filename: str) -> str:
        """把文本切分、向量化后写入向量库"""
        # ① 对整份文本算 md5，用于判断是否重复上传
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]内容已存在知识库中"

        # ② 同一来源文件重新上传时，先删除旧版本，保证每个文件只保留最新一份
        self.chroma.delete(where={"source": filename})

        # ③ 按长度决定是否切分
        if len(data) > config.max_split_char_number:
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]  # 短文本整篇作为一个片段

        # ④ 每个片段附带相同的元数据
        metadata = {
            "source": filename,  # 来源文件名
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),  # 入库时间
            "operator": "memory",  # 操作者标记
        }

        # ⑤ 写入 Chroma：内部会自动把每个片段向量化
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks],
        )

        # ⑥ 成功后记录 md5，下次上传相同内容就能跳过
        save_md5(md5_hex)
        return "[成功]内容已成功载入向量库"


if __name__ == "__main__":
    # 简单自测：直接调用上传方法
    service = KnowledgeBaseService()
    r = service.upload_by_str("李冬冬", "testfile")
    print(r)