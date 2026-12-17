from fastapi import APIRouter, HTTPException, Path, status
from app.services.ingestion_service import ingestion_service
from app.agent.graph import brand_qa_graph
from app.schemas.ingest import IngestRequest, IngestResponse
from app.schemas.ask import AskRequest, AskResponse

router = APIRouter()

@router.post(
    "/tenants/{tenant_id}/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
)
async def ingest_documents(
    tenant_id: str = Path(..., min_length=1), # Path parameter for tenant ID with a minimum length of 1, ... Means the value is required
    request: IngestRequest = ..., # Receives the request body and validates it using the IngestRequest Pydantic schema
):
    """
    Ingest URLs or raw text into the tenant-specific vector store.
    """

    try:
        result = await ingestion_service.ingest_documents(
            tenant_id=tenant_id,
            documents=[
                document.model_dump(exclude_none=True)
                for document in request.documents
            ],
        )

        return result

    except ValueError as exc: # Handle validation errors. exception raised when a function receives a value that has the correct general type but is invalid for the operation
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except Exception as exc: # This catches other unexpected exceptions. Ex.ChromaDB connection failure, Embedding service error
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {str(exc)}",
        ) from exc


@router.post(
    "/tenants/{tenant_id}/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
)
async def ask_question(
    tenant_id: str = Path(..., min_length=1),
    request: AskRequest = ...,
):
    """
    Ask a question using the tenant's ingested documents.
    """

    try:
        initial_state = {
            "tenant_id": tenant_id,
            "question": request.question,
            "retrieved_chunks": [],
            "relevant_chunks": [],
            "retry_count": 0,
            "answer": "",
            "found_in_corpus": False,
            "trace": [],
        }

        result = await brand_qa_graph.ainvoke(initial_state) # This line invokes the brand_qa_graph with the initial state, which processes the question and retrieves relevant information from the tenant's ingested documents. 

        relevant_chunks = result.get("relevant_chunks", []) # This line retrieves the relevant chunks of information from the result of the graph invocation. If no relevant chunks are found, it defaults to an empty list.

        citations = [
            {
                "source": chunk.metadata.get("source", "Unknown"),
                "brand": chunk.metadata.get("brand", "Unknown"),
                "doc_id": chunk.metadata.get("doc_id", ""),
                "chunk_index": chunk.metadata.get("chunk_index", 0),
                "content": chunk.page_content,
            } # This list comprehension iterates over the relevant chunks and constructs a list of citations. Each citation includes the source, brand, document ID, chunk index, and content of the chunk. If any metadata is missing, it defaults to "Unknown" or an empty string as appropriate.
            for chunk in relevant_chunks
        ]

        return AskResponse(
            answer=result.get("answer", ""),
            found_in_corpus=result.get("found_in_corpus", False),
            citations=citations,
            trace=result.get("trace", []),
        ) # This line constructs and returns an AskResponse object, which includes the answer to the question, a flag indicating whether the answer was found in the ingested corpus, the list of citations, and any trace information from the graph invocation. If any of these fields are missing in the result, it defaults to an empty string, False, or an empty list as appropriate.

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Question answering failed: {str(exc)}",
        ) from exc


@router.get("/health")
async def health_check():
    """
    Check API, vector database, and LLM configuration status.
    """

    vector_db_status = "healthy"
    llm_status = "configured"

    try:
        from app.vectorstore.chroma import get_vector_store

        vector_store = get_vector_store()
        vector_store.get_collection_count()

    except Exception:
        vector_db_status = "unhealthy"

    try:
        from app.core.config import settings

        if not settings.google_api_key:
            llm_status = "not_configured"

    except Exception:
        llm_status = "unhealthy"

    overall_status = (
        "healthy"
        if vector_db_status == "healthy" and llm_status == "configured"
        else "degraded"
    )

    return {
        "status": overall_status,
        "vector_database": vector_db_status,
        "llm": llm_status,
    }