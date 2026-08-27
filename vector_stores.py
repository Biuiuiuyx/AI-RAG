import dashscope
from typing import Sequence
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from bm25_retriever import BM25Retriever
import config_data as config


class MyReranker(BaseDocumentCompressor):
    model: str
    top_n: int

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
        self.bm25_retriever = None

    def _build_bm25_retriever(self) -> BM25Retriever:
        results = self.vector_store.get()

        documents = []
        for doc_text, metadata in zip(results["documents"], results["metadatas"]):
            documents.append(Document(page_content=doc_text, metadata=metadata))

        return BM25Retriever(documents, config.retriever_k)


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
        if self.bm25_retriever is None:
            self.bm25_retriever = self._build_bm25_retriever()
        ensemble_retriever = EnsembleRetriever(
            retrievers=[compression_retriever,self.bm25_retriever],
            weights=[0.7,0.3]
        )
        return ensemble_retriever


if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings

    retriever = VectorStoreService(DashScopeEmbeddings(model=config.embedding_model)).get_retriever()
    res = retriever.invoke("文件储存和分区是怎么设计的")
    print(len(res))
    for doc in res:
        print(doc.page_content)
