from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from ragdata import config_data as config
from ragdata.file_history_store import get_history
from ragdata.vector_stores import VectorStoreService


def print_prompt(prompt):
    print(prompt.to_string())
    print("=" * 20)
    return prompt


class RagService(object):
    def __init__(self, embeddings=None):
        # 检索用的 embedding 必须和入库时一致
        if embeddings is None:
            embeddings = HuggingFaceEmbeddings(
                model_name=config.embedding_model_name,
                model_kwargs={"local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        self.vector_service = VectorStoreService(embedding=embeddings)

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的参考资料为主"
                "简洁和专业回答用户的问题，参考资料：{context}"),
                ("system","并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                (
                    "user",
                    "根据以下内容，简要回答用户的问题。如果无法回答，请回复“抱歉，我无法回答”。\n\n内容：{context}\n\n问题：{question}\n\n回答：",
                ),
            ]
        )

        self.chat_model = ChatOpenAI(
            model=config.chat_model_name,
            temperature=0,
            base_url=config.chat_base_url,
            api_key=config.chat_api_key,
        )
        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]) -> str:
            if not docs:
                return "抱歉，无相关资料，我无法回答"
            return "".join(
                f"文档片段:{doc.page_content}\n文档元数据{doc.metadata}\n\n"
                for doc in docs
            )

        chain = (
            RunnablePassthrough.assign(
                context=lambda inputs: format_document(
                    retriever.invoke(inputs["question"])
                )
            )
            | self.prompt_template
            | print_prompt
            | self.chat_model
            | StrOutputParser()
        )
        # 包装成带会话历史的链：history 会注入到 prompt 的 MessagesPlaceholder
        return RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="question",
            history_messages_key="history",
        )


if __name__ == "__main__":
    # session 配置必须放在 configurable 下
    session_config = {
        "configurable": {"session_id": "user_001"},
    }
    #创建RagService实例
    res = RagService().chain.invoke({"question": "鸣人的忍术有哪些"}, config=session_config)
    print(res)
    #11
