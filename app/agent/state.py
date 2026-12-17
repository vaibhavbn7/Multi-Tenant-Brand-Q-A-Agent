from typing import List, TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict):
    tenant_id: str
    question: str
    retrieved_chunks: List[Document]
    relevant_chunks: List[Document]
    retry_count: int
    answer: str
    found_in_corpus: bool
    trace: List[str]