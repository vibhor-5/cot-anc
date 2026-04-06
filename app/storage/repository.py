from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.core.schemas import AnalysisResult, GenerationResult
from app.storage.db import connect, initialize_schema


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class SessionRecord:
    id: str
    status: str
    question: str
    model_name: str
    error: str | None
    created_at: str
    updated_at: str


class SessionRepository:
    def __init__(self, database_path: str) -> None:
        self.connection = connect(database_path)
        initialize_schema(self.connection)
        self.lock = threading.Lock()

    def create_session(self, *, question: str, model_name: str) -> SessionRecord:
        session_id = str(uuid.uuid4())
        now = _utc_now()
        with self.lock:
            self.connection.execute(
                """
                INSERT INTO sessions (id, status, question, model_name, error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, "queued", question, model_name, None, now, now),
            )
            self.connection.commit()
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> SessionRecord:
        row = self.connection.execute(
            "SELECT * FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise KeyError(session_id)
        return SessionRecord(**dict(row))

    def list_session_payload(self, session_id: str) -> dict[str, Any]:
        session = self.get_session(session_id)
        payload: dict[str, Any] = {
            "id": session.id,
            "status": session.status,
            "question": session.question,
            "model_name": session.model_name,
            "error": session.error,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
        }
        generation_row = self.connection.execute(
            "SELECT * FROM generation_results WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if generation_row is not None:
            payload["answer"] = generation_row["answer"]
            payload["raw_generation_text"] = generation_row["raw_generation_text"]
            payload["raw_trace_text"] = generation_row["raw_trace_text"]
            payload["normalized_trace_text"] = generation_row["normalized_trace_text"]
            payload["sentences"] = json.loads(generation_row["sentences_json"])
            payload["generation_metadata"] = json.loads(generation_row["generation_metadata_json"])
        analysis_row = self.connection.execute(
            "SELECT result_json FROM analysis_results WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if analysis_row is not None:
            payload["analysis"] = json.loads(analysis_row["result_json"])
        return payload

    def update_status(self, session_id: str, *, status: str, error: str | None = None) -> None:
        now = _utc_now()
        with self.lock:
            self.connection.execute(
                "UPDATE sessions SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, now, session_id),
            )
            self.connection.commit()

    def save_generation_result(self, session_id: str, generation: GenerationResult, sentences: list[str]) -> None:
        with self.lock:
            self.connection.execute(
                """
                INSERT INTO generation_results (
                    session_id,
                    answer,
                    raw_generation_text,
                    raw_trace_text,
                    normalized_trace_text,
                    sentences_json,
                    generation_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    answer = excluded.answer,
                    raw_generation_text = excluded.raw_generation_text,
                    raw_trace_text = excluded.raw_trace_text,
                    normalized_trace_text = excluded.normalized_trace_text,
                    sentences_json = excluded.sentences_json,
                    generation_metadata_json = excluded.generation_metadata_json
                """,
                (
                    session_id,
                    generation.answer,
                    generation.raw_generation_text,
                    generation.raw_trace_text,
                    generation.normalized_trace_text,
                    json.dumps(sentences),
                    json.dumps(generation.generation_metadata.model_dump()),
                ),
            )
            self.connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (_utc_now(), session_id),
            )
            self.connection.commit()

    def save_analysis_result(self, session_id: str, result: AnalysisResult) -> None:
        with self.lock:
            self.connection.execute(
                """
                INSERT INTO analysis_results (session_id, result_json)
                VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET result_json = excluded.result_json
                """,
                (session_id, result.model_dump_json()),
            )
            self.connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (_utc_now(), session_id),
            )
            self.connection.commit()
