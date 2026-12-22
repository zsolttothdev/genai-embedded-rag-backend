from pydantic import BaseModel


class HealthCheckResponse(BaseModel):
    status: str
    vector_store: str
    embedding: str
