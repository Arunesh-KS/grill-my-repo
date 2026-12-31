from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import Column, DateTime, JSON
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RepoSession(SQLModel, table=True):
    __tablename__ = "repo_sessions"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    repo_url: str = Field(index=True)
    repo_name: str
    local_path: str
    default_branch: str = "main"
    commit_sha: Optional[str] = None
    file_count: int = 0

    installed_packages: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    file_tree: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    config_files: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    readme_excerpt: Optional[str] = None

    # JD + Resume evaluation context (used starting Day 4)
    role_title: Optional[str] = None
    job_description: Optional[str] = None
    resume_text: Optional[str] = None

    # Structured Prep Dossier (competency rubric + arcs) & live evaluation board
    interview_dossier: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    competency_board: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )

    # State machine fields (used starting Day 4)
    # INGESTED | INTRO_AND_CONTEXT | TECHNICAL_EVALUATION | DESIGN_EXTENSION | WRAP_UP | COMPLETED
    current_phase: str = "INGESTED"
    current_hotspot_index: int = 0
    followups_used: int = 0
    status: str = "ready"  # cloning | ready | failed

    created_at: datetime = Field(
        default_factory=utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class Hotspot(SQLModel, table=True):
    __tablename__ = "hotspots"

    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(foreign_key="repo_sessions.id", index=True)

    # "git_churn" | "large_commit" | "fix_commit" | "interview_arc"
    source: str
    file_path: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    title: str
    details: str
    opening_question: Optional[str] = None
    score: float = 0.0
    covered: bool = False


class InterviewTurn(SQLModel, table=True):
    __tablename__ = "interview_turns"

    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(foreign_key="repo_sessions.id", index=True)
    turn_number: int
    phase: str
    role: str  # "interviewer" | "candidate"
    content: str

    focus_code: Optional[dict[str, Any]] = Field(default=None, sa_column=Column(JSON))
    bluff_alerts: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    director_telemetry: Optional[dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSON),
    )

    created_at: datetime = Field(
        default_factory=utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class Scorecard(SQLModel, table=True):
    __tablename__ = "scorecards"

    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(foreign_key="repo_sessions.id", unique=True, index=True)
    overall_score: int
    hire_signal: str  # "Strong No Hire" | "Lean No" | "Lean Hire" | "Strong Hire"

    dimension_scores: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    strengths: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    weaknesses: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    evidence_notes: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    summary: str

    created_at: datetime = Field(
        default_factory=utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )