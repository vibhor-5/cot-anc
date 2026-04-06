from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TopEdge(BaseModel):
    source_sentence_idx: int
    target_sentence_idx: int
    score: float


class RuntimeMetadata(BaseModel):
    forward_pass_ms: float = 0.0
    backward_pass_ms: float = 0.0
    matrix_computation_ms: float = 0.0
    total_analysis_ms: float = 0.0
    num_layers: int = 0
    num_heads: int = 0
    sequence_length_tokens: int = 0
    sentence_count: int = 0
    device: str = "unknown"
    dtype: str = "unknown"
    attention_impl: str = "unknown"


class ValidationMetadata(BaseModel):
    enabled: bool = False
    top_k: int = 0
    pearson: float | None = None
    spearman: float | None = None
    compared_edges: list[TopEdge] = Field(default_factory=list)
    notes: str | None = None


class GenerationMetadata(BaseModel):
    max_new_tokens: int
    temperature: float
    top_p: float
    do_sample: bool


class GenerationResult(BaseModel):
    question: str
    model_name: str
    answer: str
    raw_generation_text: str
    raw_trace_text: str
    normalized_trace_text: str
    generation_metadata: GenerationMetadata


class AnalysisResult(BaseModel):
    question: str
    model_name: str
    answer: str
    raw_trace_text: str
    normalized_trace_text: str
    sentences: list[str]
    sentence_token_ranges: list[tuple[int, int]]
    suppression_matrix: list[list[float]]
    raw_suppression_matrix: list[list[float]] | None = None
    outgoing_importance: list[float]
    incoming_importance: list[float]
    top_edges: list[TopEdge]
    runtime_metadata: RuntimeMetadata
    validation_metadata: ValidationMetadata | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)


class AnalysisRequest(BaseModel):
    question: str
    model_name: str | None = None
    take_log: bool | None = None
    max_sentences: int | None = None
    max_trace_tokens: int | None = None
    validate_top_k: int = 0
    max_new_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    device_preference: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_name: str
    device_preference: str
    preload_model: bool
    cuda_available: bool
    mps_available: bool


class WarmupResponse(BaseModel):
    status: str
    model_name: str
    device: str


class SessionCreateRequest(BaseModel):
    question: str
    model_name: str | None = None
    take_log: bool | None = None
    max_sentences: int | None = None
    max_trace_tokens: int | None = None
    validate_top_k: int = 0
    max_new_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    device_preference: str | None = None


class SessionResponse(BaseModel):
    id: str
    status: str
    question: str
    model_name: str
    error: str | None = None
    created_at: str
    updated_at: str
    answer: str | None = None
    raw_trace_text: str | None = None
    normalized_trace_text: str | None = None
    sentences: list[str] | None = None
    generation_metadata: dict[str, Any] | None = None


class SessionResultResponse(BaseModel):
    session: SessionResponse
    analysis: AnalysisResult | None = None
