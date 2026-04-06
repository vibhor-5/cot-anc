from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.core.runtime import load_model_bundle
from app.core.runtime_pipeline import compute_attribution_analysis
from app.core.schemas import (
    AnalysisRequest,
    AnalysisResult,
    HealthResponse,
    SessionCreateRequest,
    SessionResponse,
    SessionResultResponse,
    WarmupResponse,
)
from app.services.sessions import SessionService
from app.storage.repository import SessionRepository
from app.workers.jobs import build_job_runner

logger = logging.getLogger(__name__)
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    repository = SessionRepository(settings.database_path)
    jobs = build_job_runner(settings.job_workers)
    _app.state.repository = repository
    _app.state.jobs = jobs
    _app.state.session_service = SessionService(settings=settings, repository=repository, jobs=jobs)
    if settings.preload_model:
        logger.info(
            "Preloading model '%s' on device preference '%s'.",
            settings.model_name,
            settings.device_preference,
        )
        load_model_bundle(
            settings.model_name,
            device_preference=settings.device_preference,
        )
    yield
    jobs.shutdown()


app = FastAPI(
    title="CoT Attribution Analysis API",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def get_session_service() -> SessionService:
    return app.state.session_service


def _to_session_response(payload: dict) -> SessionResponse:
    return SessionResponse(
        id=payload["id"],
        status=payload["status"],
        question=payload["question"],
        model_name=payload["model_name"],
        error=payload.get("error"),
        created_at=payload["created_at"],
        updated_at=payload["updated_at"],
        answer=payload.get("answer"),
        raw_trace_text=payload.get("raw_trace_text"),
        normalized_trace_text=payload.get("normalized_trace_text"),
        sentences=payload.get("sentences"),
        generation_metadata=payload.get("generation_metadata"),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        model_name=settings.model_name,
        device_preference=settings.device_preference,
        preload_model=settings.preload_model,
        cuda_available=torch.cuda.is_available(),
        mps_available=torch.backends.mps.is_available(),
    )


@app.post("/api/warmup", response_model=WarmupResponse)
def warmup(model_name: str | None = None, device_preference: str | None = None) -> WarmupResponse:
    settings = get_settings()
    bundle = load_model_bundle(
        model_name or settings.model_name,
        device_preference=device_preference or settings.device_preference,
    )
    return WarmupResponse(
        status="ready",
        model_name=bundle.model_name,
        device=str(bundle.device),
    )


@app.post("/api/analyze", response_model=AnalysisResult)
def analyze(request: AnalysisRequest) -> AnalysisResult:
    try:
        return compute_attribution_analysis(
            question=request.question,
            model_name=request.model_name,
            take_log=request.take_log,
            max_sentences=request.max_sentences,
            max_trace_tokens=request.max_trace_tokens,
            validate_top_k=request.validate_top_k,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            device_preference=request.device_preference,
        )
    except Exception as exc:  # pragma: no cover - runtime path
        logger.exception("Analysis request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/sessions", response_model=SessionResponse)
def create_session(request: SessionCreateRequest) -> SessionResponse:
    service = get_session_service()
    session = service.create_session(
        AnalysisRequest(
            question=request.question,
            model_name=request.model_name,
            take_log=request.take_log,
            max_sentences=request.max_sentences,
            max_trace_tokens=request.max_trace_tokens,
            validate_top_k=request.validate_top_k,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            device_preference=request.device_preference,
        )
    )
    payload = service.get_session_payload(session.id)
    return _to_session_response(payload)


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
def get_session(session_id: str) -> SessionResponse:
    service = get_session_service()
    try:
        payload = service.get_session_payload(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    return _to_session_response(payload)


@app.post("/api/sessions/{session_id}/analyze", response_model=SessionResponse)
def analyze_session(session_id: str) -> SessionResponse:
    service = get_session_service()
    try:
        session = service.start_analysis(session_id)
        payload = service.get_session_payload(session.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    return _to_session_response(payload)


@app.get("/api/sessions/{session_id}/result", response_model=SessionResultResponse)
def get_session_result(session_id: str) -> SessionResultResponse:
    service = get_session_service()
    try:
        payload = service.get_session_payload(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc

    session_response = _to_session_response(payload)
    analysis_payload = payload.get("analysis")
    return SessionResultResponse(
        session=session_response,
        analysis=AnalysisResult.model_validate(analysis_payload) if analysis_payload else None,
    )
