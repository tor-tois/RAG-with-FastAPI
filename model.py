from pydantic import BaseModel, Field


class Question_Metadata(BaseModel):
    message: str
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int


class QueryRequest(BaseModel):
    """Body for POST /query/."""

    query: str = Field(..., min_length=1)
    document_id: str | None = None


class Answer(BaseModel):
    answer: str
    document_id: str | None = None
