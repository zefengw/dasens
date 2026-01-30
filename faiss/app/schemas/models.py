"""Pydantic models for API request/response schemas."""

from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, ConfigDict


class DocumentIn(BaseModel):
    """Document input schema for upsert operations."""
    
    id: str = Field(..., description="Unique document ID (e.g., US2024123456A1:ind-01)")
    patent_id: str = Field(..., description="Patent ID")
    jurisdiction: str = Field(..., description="Patent jurisdiction (e.g., US, EP)")
    text_type: str = Field(..., description="Type of text: title|abstract|independent_claim|dependent_claim|summary|desc|draw_desc")
    text: str = Field(..., description="The actual text content")
    cpc_group: Optional[List[str]] = Field(default=None, description="CPC classification groups")
    ipc_group: Optional[List[str]] = Field(default=None, description="IPC classification groups")
    filing_date: Optional[str] = Field(default=None, description="Filing date (YYYY-MM-DD)")
    patent_date: Optional[str] = Field(default=None, description="Patent publication date (YYYY-MM-DD)")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    
    # Essential TSV fields only
    patent_type: Optional[str] = Field(default=None, description="Patent type")
    patent_title: Optional[str] = Field(default=None, description="Patent title")
    withdrawn: Optional[str] = Field(default=None, description="Whether patent is withdrawn")
    application_id: Optional[str] = Field(default=None, description="Application ID")
    foreign_priority: Optional[str] = Field(default=None, description="Foreign priority information")
    inventor: Optional[str] = Field(default=None, description="Inventor(s)")
    invention_summary: Optional[str] = Field(default=None, description="Computed invention summary from summary_text + cpc_group + foreign_priority")


class DocumentOut(BaseModel):
    """Document output schema."""
    
    id: str
    patent_id: str
    jurisdiction: str
    text_type: str
    text: str
    cpc_group: Optional[List[str]] = None
    ipc_group: Optional[List[str]] = None
    filing_date: Optional[str] = None
    patent_date: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    vector_id: Optional[int] = None
    similarity_score: Optional[float] = None
    
    # Essential TSV fields only
    patent_type: Optional[str] = None
    patent_title: Optional[str] = None
    withdrawn: Optional[str] = None
    application_id: Optional[str] = None
    foreign_priority: Optional[str] = None
    inventor: Optional[str] = None
    invention_summary: Optional[str] = None


class UpsertBatchRequest(BaseModel):
    """Batch upsert request schema."""
    
    documents: List[DocumentIn] = Field(..., min_length=1, max_length=5000)
    shard_id: Optional[str] = Field(default=None, description="Target shard ID, auto-determined if not provided")
    force_reindex: bool = Field(default=False, description="Force re-embedding even if text exists")


class UpsertBatchResponse(BaseModel):
    """Batch upsert response schema."""
    
    inserted: int
    updated: int
    errors: List[str]
    shard_id: str
    processing_time: float


class QueryFilters(BaseModel):
    """Query filters for search operations."""
    
    jurisdiction: Optional[List[str]] = None
    cpc_group: Optional[List[str]] = None
    ipc_group: Optional[List[str]] = None
    date_after: Optional[str] = Field(default=None, description="Include patents after this date (YYYY-MM-DD)")
    date_before: Optional[str] = Field(default=None, description="Include patents before this date (YYYY-MM-DD)")
    text_types: Optional[List[str]] = Field(default=None, description="Filter by text types")


class QueryRequest(BaseModel):
    """Semantic query request schema."""
    
    query_text: str = Field(..., min_length=1, description="Query text to search for")
    k: int = Field(default=50, ge=1, le=1000, description="Number of results to return")
    filters: Optional[QueryFilters] = None
    shards: Optional[List[str]] = Field(default=None, description="Specific shards to search")
    nprobe: Optional[int] = Field(default=None, ge=1, le=1000, description="FAISS nprobe parameter")
    return_metadata: bool = Field(default=True, description="Include metadata in response")
    return_text: bool = Field(default=False, description="Include full text in response")


class QueryResponse(BaseModel):
    """Semantic query response schema."""
    
    results: List[DocumentOut]
    total_found: int
    processing_time: float
    shards_searched: List[str]
    query_vector_norm: float


class ClaimMatchRequest(BaseModel):
    """Claim-to-claim matching request schema."""
    
    user_claim: str = Field(..., min_length=1, description="User's claim text")
    candidate_ids: List[str] = Field(..., min_length=1, description="Patent IDs to compare against")
    limit_per_patent: int = Field(default=10, ge=1, le=100, description="Max claims to compare per patent")
    include_texts: bool = Field(default=False, description="Include claim texts in response")
    rerank: bool = Field(default=True, description="Use cross-encoder for re-ranking")
    top_n: int = Field(default=50, ge=1, le=500, description="Number of top matches to return")
    min_similarity: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum similarity threshold")


class ClaimMatch(BaseModel):
    """Individual claim match result."""
    
    patent_id: str
    claim_id: str
    claim_text: Optional[str] = None
    similarity_score: float
    rerank_score: Optional[float] = None
    claim_type: str  # independent_claim | dependent_claim


class ClaimMatchResponse(BaseModel):
    """Claim-to-claim matching response schema."""
    
    matches: List[ClaimMatch]
    user_claim_embedding_norm: float
    total_claims_compared: int
    processing_time: float
    rerank_applied: bool


class TrainRequest(BaseModel):
    """Training request schema."""
    
    shard_id: str = Field(..., description="Shard ID to train")
    sample_size: int = Field(default=200000, ge=10, description="Number of vectors to sample for training")
    params: Optional[Dict[str, Any]] = Field(default=None, description="FAISS training parameters")
    force_retrain: bool = Field(default=False, description="Force retraining even if index exists")


class TrainResponse(BaseModel):
    """Training response schema."""
    
    shard_id: str
    vectors_sampled: int
    training_time: float
    index_size_mb: float
    nlist: int
    success: bool


class HealthResponse(BaseModel):
    """Health check response schema."""
    
    model_config = ConfigDict(protected_namespaces=())
    
    status: str
    version: str
    model_name: str
    model_dimensions: int
    loaded_shards: List[str]
    total_vectors: int
    nprobe_default: int
    memory_mapped: bool
    uptime_seconds: float
    config: Dict[str, Any]


class StatsResponse(BaseModel):
    """Statistics response schema."""
    
    model_config = ConfigDict(protected_namespaces=())
    
    qps: float
    p95_latency_ms: float
    total_queries: int
    shard_sizes: Dict[str, int]
    cache_hit_rate: float
    memory_usage_mb: float


class DocumentGetRequest(BaseModel):
    """Document fetch request schema."""
    
    ids: List[str] = Field(..., min_length=1, max_length=1000, description="Document IDs to fetch")
    include_vectors: bool = Field(default=False, description="Include vector embeddings")


class DocumentGetResponse(BaseModel):
    """Document fetch response schema."""
    
    documents: List[DocumentOut]
    found: int
    missing: List[str]


class ExportIndexResponse(BaseModel):
    """Export index response schema."""
    
    shard_id: str
    file_size_mb: float
    checksum: str
    export_path: str


class ImportIndexRequest(BaseModel):
    """Import index request schema."""
    
    shard_id: str
    checksum: str
    force_overwrite: bool = Field(default=False, description="Overwrite existing shard")


class ImportIndexResponse(BaseModel):
    """Import index response schema."""
    
    shard_id: str
    success: bool
    vectors_imported: int
    import_time: float
