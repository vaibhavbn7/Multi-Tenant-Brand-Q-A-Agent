from typing import List
from pydantic import BaseModel, Field, ConfigDict


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask about the ingested brand documents",
    )

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )


class Citation(BaseModel):
    source: str
    brand: str
    doc_id: str
    chunk_index: int
    content: str


class AskResponse(BaseModel):
    answer: str
    found_in_corpus: bool
    citations: List[Citation] = Field(default_factory=list)
    trace: List[str] = Field(default_factory=list)