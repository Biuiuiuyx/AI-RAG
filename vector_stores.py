from typing import Sequence

from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
import dashscope
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document

import config_data as config

class MyReranker(BaseDocumentCompressor):
    model : str
    top_n : int

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        result = dashscope.TextReRank.call(
            model=self.model,
            top_n=self.top_n,
            query=query,
            documents=[d.page_content for d in documents],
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
        compressor = MyReranker(
            model=config.rerank_model,
            top_n=config.rerank_top_n,
        )
        b_retriever = self.vector_store.as_retriever(search_kwargs={"k": config.retriever_k})
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=b_retriever,
        )
        return compression_retriever


if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings

    retriever = VectorStoreService(DashScopeEmbeddings(model=config.embedding_model)).get_retriever()
    res = retriever.invoke("文件储存和分区是怎么设计的")
    print(len(res))
    for doc in res:
        print(doc.page_content)
