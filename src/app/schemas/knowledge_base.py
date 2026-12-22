
from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, Field

class KnowledgeBaseSource(BaseModel):
    doc_id: str
    chunk_ids: list[str]

class KnowledgeBaseQueryResponse(BaseModel):
    answer: str
    sources: list[KnowledgeBaseSource]
    
class KnowledgeBaseQueryRequest(BaseModel):
    model_config  = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="User's question in natural language about knowledgebase.",
        examples=["Hány nap szabadság jár egy évben?"],
    )


class IndexedDocument(BaseModel):
    doc_id: str
    chunk_count: int


class KnowledgeBaseDocumentsResponse(BaseModel):
    documents: list[IndexedDocument]
    total: int


class KnowledgeBaseUploadResponse(BaseModel):
    doc_id: str
    message: str