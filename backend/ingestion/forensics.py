from collections import Counter
from pathlib import Path
from typing import Any

from git import Repo

FIX_KEYWORDS = (
    "fix",
    "bug",
    "refactor",
    "revert",
    "hotfix",
    "patch",
    "error",
    "crash",
    "race",
    "perf",
    "optimiz",
    "memory",
    "timeout",
)


def _safe_summary(commit) -> str:
    raw = commit.summary
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="ignore").strip()
    return str(raw).strip()


def extract_git_forensics(
    local_path: Path,
    valid_files: list[str],
    max_commits: int = 100,
    large_commit_threshold: int = 250,
) -> list[dict[str, Any]]:
    """Inspect recent Git history for churn hotspots, large commits, and bug-fix signals."""
    valid_set = set(valid_files)
    file_churn: Counter[str] = Counter()
    large_commits: list[dict[str, Any]] = []
    fix_commits: list[dict[str, Any]] = []

    repo = Repo(local_path)
    try:
        for commit in repo.iter_commits(max_count=max_commits):
            # Skip merge commits so changes aren't double-counted
            if len(commit.parents) > 1:
                continue

            try:
                stats_files = commit.stats.files
            except Exception:
                continue

            relevant_stats = {
                path.replace("\\", "/"): s
                for path, s in stats_files.items()
                if path.replace("\\", "/") in valid_set
            }
            if not relevant_stats:
                continue

            for rel_path in relevant_stats:
                file_churn[rel_path] += 1

            total_lines = sum(
                int(s.get("insertions", 0)) + int(s.get("deletions", 0))
                for s in relevant_stats.values()
            )
            primary_file = max(
                relevant_stats.items(),
                key=lambda item: int(item[1].get("insertions", 0))
                + int(item[1].get("deletions", 0)),
            )[0]
            summary = _safe_summary(commit)
            short_sha = commit.hexsha[:7]

            if total_lines >= large_commit_threshold:
                ranked_files = sorted(
                    relevant_stats.items(),
                    key=lambda item: int(item[1].get("insertions", 0))
                    + int(item[1].get("deletions", 0)),
                    reverse=True,
                )
                top_files_str = ", ".join(path for path, _ in ranked_files[:4])
                large_commits.append(
                    {
                        "source": "large_commit",
                        "file_path": primary_file,
                        "start_line": None,
                        "end_line": None,
                        "title": f"Large commit {short_sha} ({total_lines} lines changed)",
                        "details": (
                            f"Commit '{summary}' touched {len(relevant_stats)} tracked source "
                            f"file(s) ({total_lines} insertions/deletions): {top_files_str}."
                        ),
                        "score": float(total_lines),
                    }
                )

            if any(kw in summary.lower() for kw in FIX_KEYWORDS):
                fix_commits.append(
                    {
                        "source": "fix_commit",
                        "file_path": primary_file,
                        "start_line": None,
                        "end_line": None,
                        "title": f"Fix/refactor commit {short_sha}",
                        "details": (
                            f"Commit '{summary}' modified {primary_file} "
                            f"({total_lines} lines changed)."
                        ),
                        "score": float(total_lines),
                    }
                )
    finally:
        repo.close()

    hotspots: list[dict[str, Any]] = []

    # Top 5 most frequently edited files
    for file_path, count in file_churn.most_common(5):
        if count >= 2:
            hotspots.append(
                {
                    "source": "git_churn",
                    "file_path": file_path,
                    "start_line": None,
                    "end_line": None,
                    "title": f"High-churn file ({count} recent commits)",
                    "details": f"{file_path} was modified in {count} of the last {max_commits} commits.",
                    "score": float(count * 10),
                }
            )

    # Top 3 largest commits
    large_commits.sort(key=lambda h: h["score"], reverse=True)
    hotspots.extend(large_commits[:3])

    # Up to 5 most recent fix/refactor commits
    hotspots.extend(fix_commits[:5])

    return hotspots