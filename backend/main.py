from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sqlmodel import Session, select

from backend.config import settings
from backend.db.models import Hotspot, InterviewTurn, RepoSession, Scorecard
from backend.db.session import engine, init_db
from backend.ingestion.forensics import extract_git_forensics
from backend.ingestion.repo_loader import load_repo
from backend.interview.engine import (
    generate_final_scorecard,
    process_candidate_turn,
    start_interview,
)
from backend.interview.researcher import run_pre_interview_research
from backend.interview.tools import RepoToolbox
from backend.rag.indexer import index_repository


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Grill My Repo API",
    version="0.4.0",
    description="JD-driven AI technical interviewer using repository forensics and hybrid RAG as tools.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Request / Response Models (Candidate-Safe — No Private Rubric Leakage)
# ============================================================================


class IngestRequest(BaseModel):
    repo_url: str = Field(description="Public https://github.com/<owner>/<repo> URL.")
    branch: Optional[str] = Field(default=None, description="Optional branch name.")
    role_title: Optional[str] = Field(default=None, description="Target job title.")
    job_description: Optional[str] = Field(default=None, description="Custom JD text.")
    resume_text: Optional[str] = Field(default=None, description="Optional plain-text resume.")
    preset: str = Field(
        default="applied_ai_engineer",
        description="Fallback JD preset: applied_ai_engineer | backend_sde | fullstack_engineer",
    )


class TurnRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class StartRequest(BaseModel):
    reset: bool = False


# ============================================================================
# Health & Ingestion Endpoints
# ============================================================================


@app.get("/health")
def health_check() -> dict[str, Any]:
    db_ok = False
    qdrant_ok = False
    try:
        with Session(engine) as db:
            db.exec(select(RepoSession.id).limit(1)).all()
            db_ok = True
    except Exception:
        db_ok = False

    try:
        qdrant = QdrantClient(url=settings.qdrant_url)
        qdrant.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    return {
        "status": "ok" if (db_ok and qdrant_ok) else "degraded",
        "postgres": db_ok,
        "qdrant": qdrant_ok,
        "strong_model": settings.gemini_strong_model,
        "fast_model": settings.gemini_fast_model,
    }


@app.post("/api/repos/ingest")
def ingest_and_prepare(req: IngestRequest) -> dict[str, Any]:
    """End-to-end synchronous ingestion: clone -> forensics -> Qdrant hybrid index -> Stage 1 research -> Turn 1."""
    try:
        loaded = load_repo(req.repo_url, branch=req.branch)
    except (ValueError, TimeoutError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_hotspots = extract_git_forensics(loaded.local_path, loaded.source_files)

    with Session(engine) as db:
        repo_session = RepoSession(
            id=loaded.session_id,
            repo_url=loaded.repo_url,
            repo_name=loaded.repo_name,
            local_path=loaded.local_path.as_posix(),
            default_branch=loaded.default_branch,
            commit_sha=loaded.commit_sha,
            file_count=len(loaded.source_files),
            installed_packages=loaded.installed_packages,
            file_tree=loaded.source_files,
            config_files=loaded.config_files,
            readme_excerpt=loaded.readme_excerpt,
            role_title=req.role_title,
            job_description=req.job_description,
            resume_text=req.resume_text,
            status="ready",
        )
        db.add(repo_session)
        db.flush()
        for item in raw_hotspots:
            db.add(Hotspot(session_id=loaded.session_id, **item))
        db.commit()

    chunk_count = index_repository(
        local_repo_path=loaded.local_path,
        source_files=loaded.source_files,
        session_id=loaded.session_id,
        replace_existing=True,
    )

    research = run_pre_interview_research(
        session_id=loaded.session_id,
        role_title=req.role_title,
        job_description=req.job_description,
        resume_text=req.resume_text,
        preset=req.preset,
    )

    opening = start_interview(loaded.session_id, reset=False)

    return {
        "session_id": loaded.session_id,
        "repo_name": loaded.repo_name,
        "default_branch": loaded.default_branch,
        "commit_sha": loaded.commit_sha,
        "file_count": len(loaded.source_files),
        "chunks_indexed": chunk_count,
        "prep_elapsed_s": round(research.elapsed_seconds, 2),
        "phase": opening.phase,
        "opening_turn": {
            "turn_number": opening.turn_number,
            "role": "interviewer",
            "content": opening.reply,
            "focus_code": opening.focus_code,
        },
    }


# ============================================================================
# Interview Lifecycle Endpoints (Candidate-Safe)
# ============================================================================


@app.get("/api/interview/{session_id}")
def get_interview_state(session_id: str) -> dict[str, Any]:
    """Return candidate-safe interview state and transcript (never leaks hidden rubrics/telemetry)."""
    with Session(engine) as db:
        repo_session = db.get(RepoSession, session_id)
        if repo_session is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        turns = list(
            db.exec(
                select(InterviewTurn)
                .where(InterviewTurn.session_id == session_id)
                .order_by(InterviewTurn.turn_number.asc())
            ).all()
        )
        scorecard = db.exec(
            select(Scorecard).where(Scorecard.session_id == session_id)
        ).first()

        return {
            "session_id": repo_session.id,
            "repo_name": repo_session.repo_name,
            "repo_url": repo_session.repo_url,
            "default_branch": repo_session.default_branch,
            "commit_sha": repo_session.commit_sha,
            "role_title": repo_session.role_title,
            "file_tree": repo_session.file_tree,
            "config_files": repo_session.config_files,
            "phase": repo_session.current_phase,
            "ready_for_debrief": repo_session.current_phase in ("WRAP_UP", "COMPLETED"),
            "turns": [
                {
                    "turn_number": t.turn_number,
                    "phase": t.phase,
                    "role": t.role,
                    "content": t.content,
                    "focus_code": t.focus_code,
                    "created_at": t.created_at.isoformat(),
                }
                for t in turns
            ],
            "scorecard": (
                {
                    "overall_score": scorecard.overall_score,
                    "hire_signal": scorecard.hire_signal,
                    "dimension_scores": scorecard.dimension_scores,
                    "strengths": scorecard.strengths,
                    "weaknesses": scorecard.weaknesses,
                    "evidence_notes": scorecard.evidence_notes,
                    "summary": scorecard.summary,
                }
                if scorecard
                else None
            ),
        }


@app.post("/api/interview/{session_id}/start")
def start_or_reset_interview(session_id: str, req: StartRequest) -> dict[str, Any]:
    try:
        opening = start_interview(session_id, reset=req.reset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "session_id": opening.session_id,
        "turn_number": opening.turn_number,
        "phase": opening.phase,
        "reply": opening.reply,
        "focus_code": opening.focus_code,
        "ready_for_debrief": opening.ready_for_debrief,
    }


@app.post("/api/interview/{session_id}/turn")
def submit_candidate_turn(session_id: str, req: TurnRequest) -> dict[str, Any]:
    try:
        result = process_candidate_turn(session_id=session_id, candidate_message=req.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "session_id": result.session_id,
        "turn_number": result.turn_number,
        "phase": result.phase,
        "reply": result.reply,
        "focus_code": result.focus_code,
        "ready_for_debrief": result.ready_for_debrief,
    }


@app.post("/api/interview/{session_id}/debrief")
def run_final_debrief(session_id: str) -> dict[str, Any]:
    try:
        scorecard = generate_final_scorecard(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return scorecard.model_dump()


# ============================================================================
# Hardened Read-Only File Endpoint (For Code Viewer UI)
# ============================================================================


@app.get("/api/repos/{session_id}/file")
def read_repo_file(
    session_id: str,
    path: str = Query(..., description="Relative file path inside the repository."),
) -> dict[str, Any]:
    with Session(engine) as db:
        repo_session = db.get(RepoSession, session_id)
        if repo_session is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        toolbox = RepoToolbox(repo_session)
        resolved = toolbox._resolve_allowed_file(path)
        if resolved is None:
            raise HTTPException(status_code=404, detail="File not found or not allowed.")

        canonical_path, full_path = resolved
        content = full_path.read_text(encoding="utf-8-sig", errors="ignore")
        return {
            "session_id": session_id,
            "file_path": canonical_path,
            "line_count": len(content.splitlines()),
            "content": content,
        }