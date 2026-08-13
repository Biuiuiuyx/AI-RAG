from typing import Sequence

from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document

import config_data as config
import json
from datetime import datetime
import dashscope


class MyReranker(BaseDocumentCompressor):
    model: str = config.rerank_model
    top_n: int = config.rerank_top_n

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        result = dashscope.TextReRank.call(
            model=self.model,
            query=query,
            documents=[docs.page_content for docs in documents],
            top_n=self.top_n,
        )

        reranked_documents = []

        for item in result.output.results:
            reranked_documents.append(documents[item.index])

        return reranked_documents

class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=embedding,
            persist_directory=config.persist_directory,
        )

    def get_retriever(self):

        compressor = MyReranker()

        b_retriever = self.vector_store.as_retriever(
            search_kwargs={
                "k": config.retriever_k
            }
        )

        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=b_retriever,
        )

        return b_retriever, compression_retriever


def save_debug_result(
        query,
        before_docs,
        after_docs,
        file="rerank_debug.json"
):

    data = {
        "query": query,
        "time": datetime.now().isoformat(),
        "before_rerank": [],
        "after_rerank": []
    }


    for i, doc in enumerate(before_docs):

        data["before_rerank"].append(
            {
                "rank": i + 1,
                "content": doc.page_content,
                "metadata": doc.metadata
            }
        )


    for i, doc in enumerate(after_docs):

        data["after_rerank"].append(
            {
                "rank": i + 1,
                "content": doc.page_content,
                "metadata": doc.metadata
            }
        )


    with open(
        file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )


if __name__ == '__main__':

    from langchain_community.embeddings import DashScopeEmbeddings


    service = VectorStoreService(
        DashScopeEmbeddings(
            model=config.embedding_model
        )
    )


    b_retriever, compression_retriever = service.get_retriever()


    query = "zkgui和cardv模块的关系"


    # -------------------------
    # rerank之前
    # -------------------------
    before_docs = b_retriever.invoke(query)


    print("\n====== Before Rerank ======")

    for i, doc in enumerate(before_docs):
        print(
            f"\n[{i+1}]"
        )
        print(doc.page_content[:300])


    # -------------------------
    # rerank之后
    # -------------------------
    after_docs = compression_retriever.invoke(query)


    print("\n====== After Rerank ======")

    for i, doc in enumerate(after_docs):
        print(
            f"\n[{i+1}]"
        )
        print(doc.page_content[:300])


    # 保存
    save_debug_result(
        query,
        before_docs,
        after_docs
    )