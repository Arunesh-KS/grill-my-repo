import argparse
from pathlib import Path
import time

from sqlmodel import Session, select

from backend.db.models import RepoSession
from backend.db.session import engine
from backend.rag.indexer import (
    COLLECTION_NAME,
    count_session_chunks,
    get_qdrant_client,
    get_sparse_model,
    index_repository,
    to_sparse_vector,
)
from backend.rag.retriever import search_code

DEFAULT_QUERIES = [
    ("Exact snake_case identifier", "calculate_e1rm"),
    ("Conceptual phrasing", "how does the app decide what exercises are healthy without issues"),
    ("Exact CamelCase class", "ActionFinalize"),
    ("Error handling pattern", "except Exception fallback error handling"),
    ("Negative probe (absent from repo)", "Redis caching middleware rate limiter"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3: Index repo into Qdrant and test hybrid search.")
    parser.add_argument("--session-id", help="Specific RepoSession UUID (defaults to latest session).")
    parser.add_argument("--top-k", type=int, default=3, help="Results per mode to display.")
    parser.add_argument("--query", help="Run a single custom query instead of the default suite.")
    parser.add_argument("--show-snippet", action="store_true", help="Print preview of top hybrid result.")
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
            raise SystemExit(f"Cloned repo missing on disk: {local_path}")

        client = get_qdrant_client()

        print(f"1) Indexing session {repo_session.id} ({repo_session.repo_name}) into '{COLLECTION_NAME}'...")
        t0 = time.perf_counter()
        upserted = index_repository(
            local_repo_path=local_path,
            source_files=repo_session.file_tree,
            session_id=repo_session.id,
            replace_existing=True,
            client=client,
        )
        elapsed = time.perf_counter() - t0
        stored = count_session_chunks(client, repo_session.id)
        print(f"   Indexed {upserted} chunk(s) in {elapsed:.2f}s | Exact Qdrant count for session: {stored}")
        if upserted != stored:
            raise SystemExit(f"FAIL: Expected {upserted} stored chunks, found {stored}!")

        queries = [("Custom query", args.query)] if args.query else DEFAULT_QUERIES
        sparse_model = get_sparse_model()

        print("\n2) Side-by-side retrieval comparison (Dense vs. Sparse BM25 vs. Hybrid RRF):")
        print("   (Compare rankings/symbols across modes; score scales differ by mode.)")
        for label, q in queries:
            s_vec = to_sparse_vector(next(sparse_model.query_embed([q])))
            print(f"\n[{label}] query = {q!r} | bm25_terms={len(s_vec.indices)}")
            for mode in ("dense", "sparse", "hybrid"):
                q_t0 = time.perf_counter()
                hits = search_code(
                    q,
                    session_id=repo_session.id,
                    top_k=args.top_k,
                    mode=mode,
                    client=client,
                )
                q_ms = (time.perf_counter() - q_t0) * 1000.0
                formatted = (
                    ", ".join(
                        f"{h.file_path}:{h.start_line}-{h.end_line} ({h.symbol_name}, {h.score:.3f})"
                        for h in hits
                    )
                    or "(no hits)"
                )
                print(f"  {mode:6s} ({q_ms:5.1f}ms) -> {formatted}")

                if args.show_snippet and mode == "hybrid" and hits:
                    preview = "\n      ".join(hits[0].raw_code.splitlines()[:8])
                    print(f"      [top raw_code preview]\n      {preview}")

        print("\n3) Verifying raw_code payload cleanliness:")
        check_hits = search_code("calculate_e1rm", repo_session.id, top_k=1, mode="hybrid", client=client)
        if check_hits and check_hits[0].raw_code.startswith("file: "):
            raise SystemExit("FAIL: embed_text header leaked into stored payload raw_code!")
        print("   OK — payload.raw_code contains clean source code (no embed_text header).")

        print("\n4) Verifying session_id isolation (fake UUID probe):")
        leak_hits = search_code(
            "calculate_e1rm",
            session_id="00000000-0000-0000-0000-000000000000",
            top_k=3,
            mode="hybrid",
            client=client,
        )
        print(f"   Hits for fake session_id: {len(leak_hits)} (expected: 0)")
        if leak_hits:
            raise SystemExit("FAIL: Cross-session leak detected!")

        print("\n--- DAY 3 SMOKE TEST PASSED ---")


if __name__ == "__main__":
    main()