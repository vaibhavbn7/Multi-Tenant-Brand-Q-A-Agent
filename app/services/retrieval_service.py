import asyncio
from typing import List, Optional
from langchain_core.documents import Document
from app.core.config import settings
from app.vectorstore.chroma import get_vector_store


class RetrievalService:
    def __init__(self):
        self.vector_store = get_vector_store()

    async def retrieve_documents(
        self,
        question: str,
        tenant_id: str,
        k: Optional[int] = None,
    ) -> List[Document]:
        """
        Retrieve the most relevant document chunks
        belonging only to the requested tenant.
        """

        if not tenant_id:
            raise ValueError("tenant_id is required")

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        top_k = k or settings.retrieval_top_k

        try:
            retrieved_chunks = await asyncio.to_thread(
                self.vector_store.similarity_search,
                question,
                tenant_id,
                top_k,
            )

            return retrieved_chunks

        except Exception as exc:
            raise RuntimeError(
                f"Document retrieval failed for tenant '{tenant_id}': {str(exc)}"
            ) from exc

    async def retrieve_with_scores(
        self,
        question: str,
        tenant_id: str,
        k: Optional[int] = None,
    ) -> List[tuple[Document, float]]:
        """
        Retrieve document chunks along with similarity scores.
        """

        if not tenant_id:
            raise ValueError("tenant_id is required")

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        top_k = k or settings.retrieval_top_k

        try:
            results = await asyncio.to_thread(
                self.vector_store.vector_store.similarity_search_with_score,
                question,
                k=top_k,
                filter={"tenant_id": tenant_id},
            )

            return results

        except Exception as exc:
            raise RuntimeError(
                f"Retrieval with scores failed for tenant '{tenant_id}': {str(exc)}"
            ) from exc


retrieval_service = RetrievalService()