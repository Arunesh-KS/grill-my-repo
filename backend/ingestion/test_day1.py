import sys

from qdrant_client import QdrantClient
from sqlmodel import Session

from backend.config import settings
from backend.db.models import Hotspot, RepoSession
from backend.db.session import engine, init_db
from backend.ingestion.forensics import extract_git_forensics
from backend.ingestion.repo_loader import load_repo


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m backend.ingestion.test_day1 <public_github_url> [branch]")
        raise SystemExit(1)

    repo_url = sys.argv[1]
    target_branch = sys.argv[2] if len(sys.argv) >= 3 else None

    print("1) Creating PostgreSQL tables (if missing)...")
    init_db()

    print("2) Checking Qdrant connectivity...")
    qdrant = QdrantClient(url=settings.qdrant_url)
    collections = qdrant.get_collections()
    print(f"   Qdrant connected! Existing collections: {len(collections.collections)}")

    print(f"3) Cloning & inspecting {repo_url}...")
    loaded = load_repo(repo_url, branch=target_branch)
    print(
        f"   Repo: {loaded.repo_name} (branch: {loaded.default_branch}, commit: {loaded.commit_sha[:8]}) "
        f"| Source files: {len(loaded.source_files)} | Config files: {len(loaded.config_files)} "
        f"| Packages: {len(loaded.installed_packages)}"
    )

    print("4) Running Git forensics...")
    raw_hotspots = extract_git_forensics(loaded.local_path, loaded.source_files)
    print(f"   Found {len(raw_hotspots)} Git hotspots.")

    print("5) Saving RepoSession + Hotspots to PostgreSQL...")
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
            status="ready",
        )
        db.add(repo_session)
        db.flush()  # Ensure repo_session.id is available for foreign key references

        for item in raw_hotspots:
            db.add(Hotspot(session_id=loaded.session_id, **item))

        db.commit()

    print("\n--- DAY 1 SMOKE TEST PASSED ---")
    print(f"Session ID saved in Postgres: {loaded.session_id}")
    print(f"Config files: {loaded.config_files[:15]}")
    print(f"Sample packages: {loaded.installed_packages[:15]}")
    for h in raw_hotspots[:8]:
        print(f"  [{h['source']}] {h['file_path']} - {h['title']}")


if __name__ == "__main__":
    main()