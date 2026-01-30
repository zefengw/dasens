"""Error response schemas."""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Individual error detail."""
    
    field: Optional[str] = Field(default=None, description="Field that caused the error")
    message: str = Field(..., description="Error message")
    code: Optional[str] = Field(default=None, description="Error code")


class ErrorResponse(BaseModel):
    """Standard error response schema."""
    
    error: str = Field(..., description="Main error message")
    details: Optional[List[ErrorDetail]] = Field(default=None, description="Detailed error information")
    request_id: Optional[str] = Field(default=None, description="Request identifier for tracking")
    timestamp: Optional[str] = Field(default=None, description="Error timestamp")


class ValidationErrorResponse(BaseModel):
    """Validation error response schema."""
    
    error: str = "Validation Error"
    validation_errors: List[Dict[str, Any]] = Field(..., description="Pydantic validation errors")
    request_id: Optional[str] = None


class AuthErrorResponse(BaseModel):
    """Authentication error response schema."""
    
    error: str = Field(..., description="Authentication error message")
    code: str = Field(default="AUTH_ERROR", description="Error code")


class NotFoundErrorResponse(BaseModel):
    """Not found error response schema."""
    
    error: str = "Resource not found"
    resource_type: str = Field(..., description="Type of resource not found")
    resource_id: Optional[str] = Field(default=None, description="ID of resource not found")


class RateLimitErrorResponse(BaseModel):
    """Rate limit error response schema."""
    
    error: str = "Rate limit exceeded"
    retry_after: int = Field(..., description="Seconds to wait before retrying")
    limit: int = Field(..., description="Request limit")
    window: int = Field(..., description="Time window in seconds")


class ServiceUnavailableErrorResponse(BaseModel):
    """Service unavailable error response schema."""
    
    error: str = "Service temporarily unavailable"
    reason: str = Field(..., description="Reason for unavailability")
    estimated_recovery: Optional[str] = Field(default=None, description="Estimated recovery time")


class ShardErrorResponse(BaseModel):
    """Shard-related error response schema."""
    
    error: str = Field(..., description="Shard error message")
    shard_id: str = Field(..., description="Affected shard ID")
    available_shards: List[str] = Field(default_factory=list, description="Currently available shards")


class EmbeddingErrorResponse(BaseModel):
    """Embedding service error response schema."""
    
    error: str = Field(..., description="Embedding error message")
    model_name: str = Field(..., description="Embedding model name")
    failed_texts: Optional[List[str]] = Field(default=None, description="Texts that failed to embed")


class FAISSErrorResponse(BaseModel):
    """FAISS operation error response schema."""
    
    error: str = Field(..., description="FAISS error message")
    operation: str = Field(..., description="Failed operation")
    shard_id: Optional[str] = Field(default=None, description="Affected shard ID")
    suggestion: Optional[str] = Field(default=None, description="Suggested resolution")
