import asyncio
import hashlib
from typing import Any, Dict, List, Optional

import httpx
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.vectorstore.chroma import get_vector_store


class IngestionService:
    def __init__(self):
        self.vector_store = get_vector_store()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""], # This list defines the hierarchy of separators used to split the text into chunks. The text splitter will first attempt to split the text at double newlines, then single newlines, followed by periods with a space, then single spaces, and finally, if none of these separators are found, it will split at any character. This approach helps maintain the semantic integrity of the text while creating manageable chunks for processing.
        )

    @staticmethod
    def generate_doc_id(tenant_id: str, content: str) -> str:
        """
        Generate a stable, tenant-specific document ID.
        Including tenant_id prevents identical documents belonging
        to different tenants from overwriting each other.
        """
        unique_content = f"{tenant_id}:{content}"
        return hashlib.sha256(unique_content.encode("utf-8")).hexdigest() # This line generates a SHA-256 hash of the concatenated string of tenant_id and content. The resulting hash serves as a unique identifier for the document, ensuring that even if two tenants have identical documents, they will have different IDs due to the inclusion of the tenant_id in the hash generation process.

    async def fetch_url(self, url: str) -> str:
        try:
            async with httpx.AsyncClient(
                timeout=20.0,
                follow_redirects=True,
                headers={"User-Agent": "BrandQAAgent/1.0"},
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            for element in soup(
                ["script", "style", "nav", "footer", "header", "noscript"]
            ):
                element.decompose()

            content = soup.get_text(separator="\n", strip=True) # This line extracts the visible text content from the HTML document, using a newline character as a separator between different text elements. The strip=True argument removes any leading and trailing whitespace from the extracted text, ensuring that the resulting content is clean and ready for further processing or ingestion.

            if not content:
                raise ValueError(f"No readable content found at URL: {url}")

            return content

        except httpx.TimeoutException as exc:
            raise ValueError(f"URL request timed out: {url}") from exc

        except httpx.HTTPStatusError as exc:
            raise ValueError(
                f"Unable to fetch URL. HTTP status: {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise ValueError(f"Unable to reach URL: {url}") from exc

    async def ingest_document(
        self,
        tenant_id: str,
        document_data: Dict[str, Any],
    ) -> Dict[str, Any]:

        if not tenant_id:
            raise ValueError("tenant_id is required")

        url: Optional[str] = document_data.get("url")
        raw_text: Optional[str] = document_data.get("text")
        brand: str = document_data.get("brand", "Unknown")
        source: str = document_data.get("source", url or "manual")

        if url:
            content = await self.fetch_url(url)
            source = url

        elif raw_text:
            content = raw_text.strip()

        else:
            raise ValueError("Each document must contain either 'url' or 'text'")

        if not content:
            raise ValueError("Document content cannot be empty")

        doc_id = self.generate_doc_id(tenant_id, content)

        chunks = self.text_splitter.split_text(content)

        if not chunks:
            raise ValueError("No chunks were generated from the document")

        documents: List[Document] = []
        vector_ids: List[str] = []

        for index, chunk in enumerate(chunks):
            metadata = {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "chunk_index": index,
                "source": source,
                "brand": brand,
            }

            documents.append(
                Document(
                    page_content=chunk,
                    metadata=metadata,
                )
            )

            vector_ids.append(f"{doc_id}-{index}")

        stored_count = await asyncio.to_thread(
            self.vector_store.add_documents,
            documents,
            vector_ids,
            tenant_id,
        )

        return {
            "doc_id": doc_id,
            "source": source,
            "brand": brand,
            "chunks_stored": stored_count,
        }

    async def ingest_documents(
        self,
        tenant_id: str,
        documents: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        if not documents:
            raise ValueError("At least one document is required")

        results = []

        for document_data in documents:
            result = await self.ingest_document(
                tenant_id=tenant_id,
                document_data=document_data,
            )
            results.append(result)

        return {
            "tenant_id": tenant_id,
            "documents_stored": len(results),
            "chunks_stored": sum(
                result["chunks_stored"] for result in results
            ),
            "documents": results,
        }


ingestion_service = IngestionService()