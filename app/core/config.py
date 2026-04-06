from __future__ import annotations

import os
from functools import lru_cache
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Settings:
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    max_trace_tokens: int = 1024
    max_sentences: int = 40
    take_log: bool = True
    device_preference: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    preload_model: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    database_path: str = "data/app.db"
    job_workers: int = 1


DEFAULT_SETTINGS = Settings()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    take_log = os.getenv("TAKE_LOG", "true").strip().lower() in {"1", "true", "yes", "on"}
    return Settings(
        model_name=os.getenv("MODEL_NAME", DEFAULT_SETTINGS.model_name),
        max_trace_tokens=int(os.getenv("MAX_TRACE_TOKENS", DEFAULT_SETTINGS.max_trace_tokens)),
        max_sentences=int(os.getenv("MAX_SENTENCES", DEFAULT_SETTINGS.max_sentences)),
        take_log=take_log,
        device_preference=os.getenv("DEVICE_PREFERENCE", DEFAULT_SETTINGS.device_preference),  # type: ignore[arg-type]
        preload_model=os.getenv("PRELOAD_MODEL", "false").strip().lower() in {"1", "true", "yes", "on"},
        api_host=os.getenv("API_HOST", DEFAULT_SETTINGS.api_host),
        api_port=int(os.getenv("API_PORT", DEFAULT_SETTINGS.api_port)),
        database_path=os.getenv("DATABASE_PATH", DEFAULT_SETTINGS.database_path),
        job_workers=int(os.getenv("JOB_WORKERS", DEFAULT_SETTINGS.job_workers)),
    )
