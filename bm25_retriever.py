from typing import Any
import jieba
from rank_bm25 import BM25Okapi
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document


class BM25Retriever(BaseRetriever):
    documents: list[Document]
    k: int
    bm25: Any = None

    def __init__(self, documents, k=5, *args: Any, **kwargs: Any):
        super().__init__(documents=documents, k=k, **kwargs)
        self.documents = documents
        self.k = k
        if documents:
            tokenized_docs = [list(jieba.cut(doc.page_content)) for doc in documents]
            self.bm25 = BM25Okapi(tokenized_docs)

    def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if not self.documents or self.bm25 is None:
            return []
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[i] for i in ranked_indices[:self.k]]
