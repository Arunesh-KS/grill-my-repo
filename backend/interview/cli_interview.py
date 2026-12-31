import argparse
from pathlib import Path

from sqlmodel import Session, select

from backend.db.models import RepoSession
from backend.db.session import engine
from backend.interview.engine import (
    generate_final_scorecard,
    process_candidate_turn,
    start_interview,
)
from backend.interview.tools import RepoToolbox


def _print_focus_preview(repo_session: RepoSession, focus_code: dict | None) -> None:
    if not focus_code or not focus_code.get("file_path"):
        return
    fp = focus_code["file_path"]
    s = int(focus_code.get("start_line") or 1)
    e = int(focus_code.get("end_line") or s + 20)
    print(f"\n[FOCUS CODE] {fp}:L{s}-{e}")
    repo_root = Path(repo_session.local_path)
    if not repo_root.is_dir():
        return
    toolbox = RepoToolbox(repo_session)
    resolved = toolbox._resolve_allowed_file(fp)
    if resolved is None:
        return
    _, full_path = resolved
    lines = full_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    preview_end = min(e, s + 14, len(lines))
    for ln in range(s, preview_end + 1):
        print(f"  {ln:4d} | {lines[ln - 1]}")
    if e > preview_end:
        print(f"       | ... ({e - preview_end} more lines in focus range)")


def _print_telemetry(telemetry: dict, board: dict) -> None:
    timings = telemetry.get("timings_s") or {}
    tools = telemetry.get("tool_trace") or []
    print("\n--- [PRIVATE TELEMETRY — NOT SHOWN TO CANDIDATE] ---")
    if telemetry.get("model_used"):
        print(
            f"  Model: {telemetry['model_used']} | Move: {telemetry.get('requested_move')} "
            f"-> {telemetry.get('effective_move')} | Arc: {telemetry.get('active_arc_id')}"
        )
    if timings:
        print(
            f"  Latency: total={timings.get('total')}s "
            f"(tool_phase={timings.get('tool_phase')}s, turn_phase={timings.get('turn_phase')}s)"
        )
    if tools:
        print(f"  Tools called ({len(tools)}):")
        for t in tools:
            print(f"    - {t['tool']}({t['args']}) -> {t['status']} ({t['output_chars']} chars)")
    else:
        print("  Tools called: 0 (used pre-loaded open code context)")
    if telemetry.get("evaluation_note"):
        print(f"  Eval note: {telemetry['evaluation_note']}")
    if board:
        summary = " | ".join(f"{cid}:{data.get('status')}" for cid, data in board.items())
        print(f"  Board: {summary}")
    print("----------------------------------------------------")


def _print_scorecard(session_id: str, debrief_model: str | None) -> None:
    print("\nGenerating Stage 3 Final Debrief Scorecard (single strong-model pass)...")
    sc = generate_final_scorecard(session_id, model_name=debrief_model)
    print("\n====================================================")
    print(f"FINAL HIRING SCORECARD: {sc.hire_signal} ({sc.overall_score}/100)")
    print("====================================================")
    print(f"\nSummary:\n{sc.summary}")
    print(f"\nResume & Codebase Alignment:\n{sc.resume_alignment_summary}")
    print("\nCompetency Breakdown:")
    for c in sc.competency_results:
        print(f"  * {c.name} ({c.competency_id}) -> {c.rating.upper()} ({c.score}/100)")
        print(f"      Assessment: {c.assessment}")
        if c.code_citations:
            print(f"      Code refs : {', '.join(c.code_citations)}")
        if c.candidate_quotes:
            print(f"      Quotes    : {c.candidate_quotes}")
    print("\nStrengths:")
    for s in sc.strengths:
        print(f"  + {s}")
    print("\nWeaknesses / Growth Areas:")
    for w in sc.weaknesses:
        print(f"  - {w}")
    if sc.integrity_flags:
        print("\nIntegrity Flags:")
        for flag in sc.integrity_flags:
            print(f"  ! {flag}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive terminal runner for Day 4 Live Interview.")
    parser.add_argument("--session-id", help="RepoSession UUID (defaults to latest researched session).")
    parser.add_argument("--reset", action="store_true", help="Reset previous turns and restart from Turn 1.")
    parser.add_argument("--model", help="Override GEMINI_FAST_MODEL for live interview turns.")
    parser.add_argument("--debrief-model", help="Override GEMINI_STRONG_MODEL for final debrief.")
    parser.add_argument("--hide-private", action="store_true", help="Hide private telemetry for realistic candidate view.")
    args = parser.parse_args()

    with Session(engine) as db:
        if args.session_id:
            repo_session = db.get(RepoSession, args.session_id)
        else:
            repo_session = db.exec(
                select(RepoSession).order_by(RepoSession.created_at.desc())
            ).first()
        if repo_session is None:
            raise SystemExit("No RepoSession found in PostgreSQL.")
        if not repo_session.interview_dossier:
            raise SystemExit("Session has no InterviewDossier. Run backend.interview.researcher first.")
        session_id = repo_session.id
        repo_name = repo_session.repo_name
        role_title = repo_session.role_title or "Software Engineer"

    print(f"=== GRILL MY REPO — LIVE INTERVIEW ({repo_name} | {role_title}) ===")
    print("Commands: type '/debrief' to end early & score, '/quit' to exit.\n")

    opening = start_interview(session_id, reset=args.reset)
    _print_focus_preview(repo_session, opening.focus_code)
    print(f"\n[INTERVIEWER | Turn {opening.turn_number} | {opening.phase}]\n{opening.reply}\n")

    if opening.ready_for_debrief:
        _print_scorecard(session_id, args.debrief_model)
        return

    while True:
        try:
            user_input = input("[YOU] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interview.")
            return

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit"):
            print("Exiting interview (state saved in Postgres).")
            return
        if user_input.lower() == "/debrief":
            _print_scorecard(session_id, args.debrief_model)
            return

        result = process_candidate_turn(
            session_id=session_id,
            candidate_message=user_input,
            model_name=args.model,
        )

        if not args.hide_private:
            _print_telemetry(result.telemetry, result.competency_board)

        _print_focus_preview(repo_session, result.focus_code)
        print(f"\n[INTERVIEWER | Turn {result.turn_number} | {result.phase}]\n{result.reply}\n")

        if result.ready_for_debrief:
            _print_scorecard(session_id, args.debrief_model)
            return


if __name__ == "__main__":
    main()