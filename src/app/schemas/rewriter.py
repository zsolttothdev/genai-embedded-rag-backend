from pydantic import BaseModel, ConfigDict, Field


class RewriterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Az eredeti, nyers kérdés, amelyet a rewriter agent átalakít.",
        examples=["Ki mondja meg, hogy mikor mehetek szabira?"],
    )


class RewriterResponse(BaseModel):
    original: str
    rewritten: str
