
from types import SimpleNamespace

from app.vectorstore.chroma import ChromaVectorStore

class FakeChroma:
    """Fake vector database containing documents for two tenants."""

    def __init__(self):
        self.documents = [
            SimpleNamespace(
                page_content="Apple makes iPhones.",
                metadata={"tenant_id": "tenant_1"},
            ),
            SimpleNamespace(
                page_content="Nike makes sportswear.",
                metadata={"tenant_id": "tenant_2"},
            ),
        ]

    def similarity_search(self, query, k=5, filter=None):
        # Simulate ChromaDB metadata filtering.
        tenant_id = filter.get("tenant_id")
        return [
            doc for doc in self.documents
            if doc.metadata["tenant_id"] == tenant_id
        ][:k]

def test_tenant_isolation():
    store = ChromaVectorStore.__new__(ChromaVectorStore)
    store.vector_store = FakeChroma()

    tenant_1_results = store.similarity_search(
        query="What products are offered?",
        tenant_id="tenant_1",
        k=5,
    )

    tenant_2_results = store.similarity_search(
        query="What products are offered?",
        tenant_id="tenant_2",
        k=5,
    )

    assert len(tenant_1_results) == 1
    assert tenant_1_results[0].metadata["tenant_id"] == "tenant_1"
    assert "Apple" in tenant_1_results[0].page_content

    assert len(tenant_2_results) == 1
    assert tenant_2_results[0].metadata["tenant_id"] == "tenant_2"
    assert "Nike" in tenant_2_results[0].page_content

    # Ensure tenant_1 cannot retrieve tenant_2's document.
    assert all(
        doc.metadata["tenant_id"] == "tenant_1"
        for doc in tenant_1_results
    )