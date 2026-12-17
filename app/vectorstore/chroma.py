from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import chromadb

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import settings


class ChromaVectorStore:
    """
    Manages ChromaDB vector storage and retrieval
    using Google Gemini embeddings.
    """

    def __init__(self):
        # Create persistent storage directory
        persist_directory = Path(
            settings.chroma_persist_directory
        )
        persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(persist_directory)
        )

        # Initialize Gemini embedding model
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.google_api_key
        )

        # Initialize vector store
        self.vector_store = Chroma(
            client=self.client,
            collection_name=settings.chroma_collection_name,
            embedding_function=self.embeddings,
            collection_metadata={
                "hnsw:space": "cosine"
            }
        )

    def add_documents(
        self,
        documents: List[Document],
        ids: List[str],
        tenant_id: str
    ) -> int:
        """
        Store document chunks with tenant metadata.

        IDs are supplied by the ingestion service.
        Reusing an ID updates the existing vector.
        """

        if not tenant_id:
            raise ValueError("tenant_id is required")

        if len(documents) != len(ids):
            raise ValueError(
                "Number of documents and IDs must match"
            )

        if not documents:
            return 0

        # Attach tenant metadata to every document
        tenant_documents = []

        for document in documents:
            metadata = document.metadata.copy()
            metadata["tenant_id"] = tenant_id

            tenant_documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata
                )
            )

        # Add or update vectors using stable IDs
        self.vector_store.add_documents(
            documents=tenant_documents,
            ids=ids
        )

        return len(tenant_documents) # Return the number of documents added or updated

    def similarity_search(
        self,
        query: str,
        tenant_id: str,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve the most relevant chunks
        belonging only to the requested tenant.
        """

        if not tenant_id:
            raise ValueError("tenant_id is required")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        top_k = k or settings.retrieval_top_k

        results = self.vector_store.similarity_search(
            query=query,
            k=top_k,
            filter={
                "tenant_id": tenant_id
            }
        )

        return results

# This method deletes all chunks belonging to a particular document for a specific tenant.
    def delete_document(
        self,
        doc_id: str,
        tenant_id: str
    ) -> None:
        """
        Delete all chunks belonging to a document
        for the specified tenant only.
        """

        if not tenant_id:
            raise ValueError("tenant_id is required")

        self.vector_store.delete(
            filter={
                "$and": [ # Ensure both tenant_id and doc_id match
                    {"tenant_id": tenant_id},
                    {"doc_id": doc_id}
                ]
            }
        )

# This method returns the total number of vectors stored in the configured ChromaDB collection.
    def get_collection_count(self) -> int:
        """
        Return total number of stored vectors.
        """

        return self.client.get_collection(
            name=settings.chroma_collection_name
        ).count()


# This function creates and returns the vector store instance.
@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """
    Return a cached vector store instance.
    """

    return ChromaVectorStore()
