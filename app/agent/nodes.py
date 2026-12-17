from typing import List
from langchain_core.documents import Document
from app.agent.state import AgentState
from app.services.llm_service import llm_service
from app.services.retrieval_service import retrieval_service
from app.core.config import settings


async def retrieve_node(state: AgentState) -> dict:
    """Retrieve the top relevant chunks for the current tenant."""

    question = state["question"]
    tenant_id = state["tenant_id"]

    chunks = await retrieval_service.retrieve_documents(
        question=question,
        tenant_id=tenant_id,
        k=settings.retrieval_top_k,
    )

    return {
        "retrieved_chunks": chunks,
        "trace": state.get("trace", []) + [
            f"Retrieved {len(chunks)} chunks for tenant '{tenant_id}'."
        ],
    }


async def grade_node(state: AgentState) -> dict:
    """Grade retrieved chunks for relevance to the question."""

    retrieved_chunks: List[Document] = state.get("retrieved_chunks", [])
    relevant_chunks = []

    for chunk in retrieved_chunks:
        is_relevant = await llm_service.grade_chunk(
            question=state["question"],
            chunk=chunk,
        )

        if is_relevant:
            relevant_chunks.append(chunk)

    return {
        "relevant_chunks": relevant_chunks,
        "trace": state.get("trace", []) + [
            f"Graded {len(retrieved_chunks)} chunks; "
            f"{len(relevant_chunks)} are relevant."
        ],
    }


async def rewrite_node(state: AgentState) -> dict:
    """Rewrite the question once when no relevant chunks are found."""

    rewritten_question = await llm_service.rewrite_question(
        state["question"]
    )

    return {
        "question": rewritten_question,
        "retry_count": state.get("retry_count", 0) + 1,
        "trace": state.get("trace", []) + [
            "No relevant chunks found. Rewrote the question for one retry."
        ],
    }


async def answer_node(state: AgentState) -> dict:
    """Generate an answer using only relevant retrieved chunks."""

    relevant_chunks = state.get("relevant_chunks", [])

    if not relevant_chunks:
        return {
            "answer": (
                "The provided documents do not contain information "
                "to answer this question."
            ),
            "found_in_corpus": False,
            "trace": state.get("trace", []) + [
                "No relevant information found after retry."
            ],
        }

    answer = await llm_service.generate_answer(
        question=state["question"],
        relevant_chunks=relevant_chunks,
    )

    return {
        "answer": answer,
        "found_in_corpus": True,
        "trace": state.get("trace", []) + [
            "Generated an answer using relevant document chunks."
        ],
    }


def route_after_grading(state: AgentState) -> str:
    """Decide whether to answer, retry retrieval, or stop."""

    if state.get("relevant_chunks"):
        return "answer"

    if state.get("retry_count", 0) < settings.max_retries:
        return "rewrite"

    return "answer"