from langchain_chroma import Chroma
from ragdata import config_data as config

class VectorStoreService(object):
    def __init__(self,embedding):
        self.embedding=embedding
        self.vector_store=Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )
    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k":config.similarity_threshold,      # 最多返回几条
                "score_threshold":config.score_threshold,  # 低于该分数就过滤
            }
        )
if __name__=='__main__':
    from langchain_huggingface import HuggingFaceEmbeddings
    embeddings=HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"local_files_only":True},  # 只用本地缓存，避免联网检查卡住
        encode_kwargs={"normalize_embeddings":True},
    )
    retriever=VectorStoreService(embeddings).get_retriever()
    docs=retriever.invoke("佐助的忍术")
    print(docs)