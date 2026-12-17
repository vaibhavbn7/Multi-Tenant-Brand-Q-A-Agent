from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict, model_validator


class DocumentInput(BaseModel):
    url: Optional[str] = Field(
        default=None,
        description="Public URL of the document to ingest",
    )

    text: Optional[str] = Field(
        default=None,
        description="Raw text content to ingest",
    )

    source: Optional[str] = Field(
        default=None,
        description="Source name or reference for raw text",
    )

    brand: str = Field(
        default="Unknown",
        min_length=1,
        description="Brand associated with the document",
    )

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    @model_validator(mode="after")
    def validate_document_source(self):
        if bool(self.url) == bool(self.text):
            raise ValueError(
                "Provide exactly one of 'url' or 'text' for each document"
            )

        return self


class IngestRequest(BaseModel):
    documents: List[DocumentInput] = Field(
        ...,
        min_length=1,
        description="List of URLs or raw text documents to ingest",
    )

    model_config = ConfigDict(
        extra="forbid",
    )


class IngestDocumentResult(BaseModel):
    doc_id: str
    source: str
    brand: str
    chunks_stored: int


class IngestResponse(BaseModel):
    tenant_id: str
    documents_stored: int
    chunks_stored: int
    documents: List[IngestDocumentResult] = Field(default_factory=list)