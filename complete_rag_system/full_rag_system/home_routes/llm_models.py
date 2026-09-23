from pydantic import BaseModel, Field
from datetime import datetime, timezone


class ChatRequest(BaseModel):

    # message is out users prompt to the chatbot
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's message to the agent"
    )

    # thread saves the response
    thread_id: str = Field(
        default="default",
        description="conversation thread ID"
    )


class ChatResponse(BaseModel):
    # Models response to the user

    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat())


class HealthResponse(BaseModel):
    status: str = "healthy",
    environment: str
    version: str = "1.0.0"
    checks: dict = {}


class MetricsResponse(BaseModel):
    # get some more info about response sent to user
    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int


class ErrorResponse(BaseModel):
    # An error handler for our backend
    error: str
    details: str | None = None
    request_id: str | None = None
