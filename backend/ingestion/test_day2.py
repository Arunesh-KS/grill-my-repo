import argparse
from collections import Counter
from pathlib import Path

from sqlmodel import Session, select

from backend.db.models import RepoSession
from backend.db.session import engine
from backend.ingestion.ast_chunker import chunk_repository
from backend.ingestion.repo_map import build_repo_map, render_repo_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 2: Verify Tree-sitter AST chunking and Repo Architecture Map."
    )
    parser.add_argument("--session-id", help="Specific RepoSession UUID (defaults to latest session).")
    parser.add_argument("--preview", type=int, default=1, help="Number of full embed_text chunks to print.")
    parser.add_argument("--max-map-chars", type=int, default=9000, help="Character budget for rendered repo map.")
    args = parser.parse_args()

    with Session(engine) as db:
        if args.session_id:
            repo_session = db.get(RepoSession, args.session_id)
        else:
            repo_session = db.exec(
                select(RepoSession).order_by(RepoSession.created_at.desc())
            ).first()

        if repo_session is None:
            raise SystemExit("No RepoSession found in PostgreSQL. Run test_day1.py first.")

        local_path = Path(repo_session.local_path)
        if not local_path.is_dir():
            raise SystemExit(f"Cloned folder missing on disk: {local_path}")

        print(f"Inspecting session: {repo_session.id}")
        print(f"Repo: {repo_session.repo_name} ({repo_session.file_count} files)")

        chunks = chunk_repository(local_path, repo_session.file_tree, session_id=repo_session.id)
        type_counts = Counter(c.symbol_type for c in chunks)
        lang_counts = Counter(c.language for c in chunks)

        print(f"\n=== AST CHUNKS ({len(chunks)} total) ===")
        print(f"By language: {dict(lang_counts)}")
        print(f"By symbol_type: {dict(type_counts)}")
        for c in chunks[:30]:
            print(
                f"  - [{c.symbol_type:16}] {c.file_path}:{c.start_line}-{c.end_line} "
                f"({c.line_count:3}L) -> {c.symbol_name}"
            )
        if len(chunks) > 30:
            print(f"  ... and {len(chunks) - 30} more chunks")

        if args.preview > 0 and chunks:
            print("\n=== SAMPLE embed_text PREVIEW ===")
            for sample in chunks[: args.preview]:
                snippet = "\n".join(sample.embed_text.splitlines()[:18])
                print(snippet)
                if len(sample.embed_text.splitlines()) > 18:
                    print("  ... [truncated for preview]")
                print("-" * 50)

        repo_map = build_repo_map(
            local_repo_path=local_path,
            source_files=repo_session.file_tree,
            chunks=chunks,
            session_id=repo_session.id,
        )
        rendered = render_repo_map(repo_map, max_chars=args.max_map_chars)
        print(f"\n=== REPO ARCHITECTURE MAP ({len(rendered)} chars) ===")
        print(rendered)

        print("\n--- DAY 2 SMOKE TEST PASSED ---")


if __name__ == "__main__":
    main()