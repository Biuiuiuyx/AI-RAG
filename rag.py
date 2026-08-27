from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
import os
from file_history_store import get_history

def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt

class RagService:
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(
                model=config.embedding_model,
            ),
        )
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以提供的资料为参考"
                           "简洁专业地回答问题。参考资料：{context}"),
                ("system", "并且提供用户历史记录如下："),
                MessagesPlaceholder("history"),
                ("user", "请回答：{input}")
            ]
        )
        self.chat_model = ChatOpenAI(
            model=config.chat_model,
            base_url=config.base_url,
            streaming=True,
            # api_key=os.getenv("OPENAI_API_KEY"),
        )

        self.prompt_rewrite = ChatPromptTemplate.from_messages(
            [
                ("system","你是一个查询改写助手。根据对话历史，将用户的最新问题改写为更具体、更详细的新问题。"
                          "如果用户的问题已经很具体、很详细，则直接返回原问题。"
                          "只返回改写后的问题，不要返回其他内容。"),
                MessagesPlaceholder("history"),
                ("user", "{input}")
            ]
        )

        self.rewrite_chain = self.prompt_rewrite | self.chat_model | StrOutputParser()

        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def format_for_retriever(value):
            query = value["input"]
            history = value.get("history", [])
            if history:
                rewritten_query = self.rewrite_chain.invoke({"input": query, "history": history})
                print(f"Original Query: {query}")
                print(f"Rewritten Query: {rewritten_query}")
                return rewritten_query
            return query

        def format_for_prompt_template(value):
            res = {}
            res["input"] = value["input"]["input"]
            res["history"] = value["input"]["history"]
            res["context"] = value["context"]
            return res

        def format_document(docs: list[Document]):
            if not docs:
                return "无参考资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据{doc.metadata}\n\n"
            return formatted_str
        chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(format_for_retriever) | retriever | format_document
            } | RunnableLambda(format_for_prompt_template) | self.prompt_template | print_prompt | self.chat_model | StrOutputParser()
        )
        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )
        return conversation_chain


if __name__ == "__main__":
    session_config = {
        "configurable":{
            "session_id":"user_001"
        }
    }
    res = RagService().chain.invoke({"input": "身高175体重150斤，推荐尺码？"}, session_config)
    print(res)

    # session_config = {"configurable": {"session_id": "user_001"}}
    # chain = RagService().chain
    #
    # # 流式调用，逐块打印
    # for chunk in chain.stream({"input": "牛仔材质保养建议？"}, config=session_config):
    #     print(chunk, end="", flush=True)
    # print()  # 最后换行