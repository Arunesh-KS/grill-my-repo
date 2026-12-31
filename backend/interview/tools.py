from pathlib import Path
import re
from typing import Any

from git import GitCommandError, InvalidGitRepositoryError, Repo

from backend.db.models import RepoSession
from backend.ingestion.repo_loader import (
    _is_safe_repo_file,
    collect_config_files,
    sanitize_untrusted_text,
)
from backend.rag.retriever import search_code as qdrant_search_code

MAX_LINES_PER_READ = 120
MAX_DIFF_CHARS = 3000
MAX_TOOL_OUTPUT_CHARS = 8000
SAFE_GIT_REF_RE = re.compile(r"^[A-Za-z0-9_.-]{4,40}$")
README_CANDIDATES = ("README.md", "readme.md", "README.MD", "Readme.md")


def wrap_untrusted(
    tag: str,
    text: str,
    strip_html_comments: bool = False,
    **attrs: Any,
) -> str:
    """Wrap candidate/repo data in a tag-escaped untrusted envelope."""
    cleaned = sanitize_untrusted_text(text or "", strip_html_comments=strip_html_comments)
    # Prevent untrusted text from closing our delimiter block prematurely.
    close_pattern = re.compile(rf"\[/\s*{re.escape(tag)}\s*\]", flags=re.IGNORECASE)
    safe_body = close_pattern.sub(f"[escaped_close_{tag}]", cleaned)

    attr_str = ""
    if attrs:
        parts = [f'{k}="{str(v).replace(chr(34), chr(39))}"' for k, v in attrs.items() if v is not None]
        if parts:
            attr_str = " " + " ".join(parts)

    return f"[{tag}{attr_str}]\n{safe_body}\n[/{tag}]"


def _truncate(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... [truncated]"


class RepoToolbox:
    """Security-hardened, read-only repository toolbelt scoped to one RepoSession."""

    def __init__(self, repo_session: RepoSession) -> None:
        self.session_id = repo_session.id
        self.repo_name = repo_session.repo_name
        self.repo_root = Path(repo_session.local_path).resolve()
        self.installed_packages = list(repo_session.installed_packages or [])

        source_files = list(repo_session.file_tree or [])
        config_files = list(repo_session.config_files or [])
        # Backfill config files on disk for sessions ingested before config_files was stored
        if not config_files and self.repo_root.is_dir():
            config_files = collect_config_files(self.repo_root)

        self.source_files = source_files
        self.config_files = config_files
        self.allowed_files: set[str] = set(source_files) | set(config_files)

        if self.repo_root.is_dir():
            for name in README_CANDIDATES:
                candidate = self.repo_root / name
                if _is_safe_repo_file(candidate, self.repo_root):
                    self.allowed_files.add(name)

    def _resolve_allowed_file(self, requested_path: str) -> tuple[str, Path] | None:
        if not requested_path or not self.repo_root.is_dir():
            return None

        normalized = requested_path.strip().replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        normalized = normalized.lstrip("/")

        if not normalized or normalized not in self.allowed_files:
            return None

        # Double-check .env exclusion even if anything unexpected ever entered the set
        if Path(normalized).name.lower().startswith(".env"):
            return None

        full_path = self.repo_root / normalized
        if not _is_safe_repo_file(full_path, self.repo_root):
            return None

        return normalized, full_path

    def validate_focus_code(
        self,
        file_path: str | None,
        start_line: int | None,
        end_line: int | None,
        reason: str | None = None,
    ) -> dict[str, Any] | None:
        """Deterministically validate file_path and clamp line ranges against the file on disk."""
        if not file_path:
            return None

        resolved = self._resolve_allowed_file(file_path)
        if resolved is None:
            return None

        canonical_path, full_path = resolved
        try:
            text = full_path.read_text(encoding="utf-8-sig", errors="ignore")
        except OSError:
            return None

        total_lines = len(text.splitlines())
        if total_lines == 0:
            return None

        s_line = 1 if start_line is None else max(1, min(int(start_line), total_lines))
        if end_line is None:
            e_line = min(total_lines, s_line + 30)
        else:
            e_line = max(s_line, min(int(end_line), total_lines))

        result: dict[str, Any] = {
            "file_path": canonical_path,
            "start_line": s_line,
            "end_line": e_line,
        }
        if reason:
            result["reason"] = reason.strip()
        return result

    # ------------------------------------------------------------------------
    # Tool Implementations
    # ------------------------------------------------------------------------

    def search_code(self, query: str, top_k: int = 3) -> str:
        cleaned = (query or "").strip()
        if not cleaned:
            return "Error: query must be non-empty."

        k = max(1, min(int(top_k), 5))
        hits = qdrant_search_code(
            query=cleaned,
            session_id=self.session_id,
            top_k=k,
            mode="hybrid",
        )
        if not hits:
            return f"No indexed code chunks matched query={cleaned!r} in this session."

        blocks = [
            f"Hybrid search candidates for query={cleaned!r} (candidates only—verify actual logic before concluding):"
        ]
        for idx, hit in enumerate(hits, start=1):
            wrapped = wrap_untrusted(
                "UNTRUSTED_REPO_CODE",
                hit.raw_code,
                file=hit.file_path,
                symbol=hit.symbol_name,
                lines=f"{hit.start_line}-{hit.end_line}",
            )
            blocks.append(
                f"\n--- Candidate {idx}: {hit.file_path}:{hit.start_line}-{hit.end_line} "
                f"({hit.symbol_type} {hit.symbol_name}, rrf={hit.score:.3f}) ---\n{wrapped}"
            )
        return _truncate("\n".join(blocks))

    def read_file_lines(
        self,
        file_path: str,
        start_line: int = 1,
        end_line: int = 100,
    ) -> str:
        resolved = self._resolve_allowed_file(file_path)
        if resolved is None:
            sample = ", ".join(sorted(self.allowed_files)[:20])
            return (
                f"Error: file_path {file_path!r} is not in this repository's allowed file list. "
                f"Available files include: {sample}"
            )

        canonical_path, full_path = resolved
        try:
            lines = full_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
        except OSError as exc:
            return f"Error reading {canonical_path}: {exc}"

        total = len(lines)
        if total == 0:
            return f"{canonical_path} is empty (0 lines)."

        s_line = max(1, min(int(start_line), total))
        requested_end = max(s_line, int(end_line))
        capped_end = min(total, requested_end, s_line + MAX_LINES_PER_READ - 1)
        was_capped = capped_end < min(total, requested_end)

        numbered = "\n".join(
            f"L{idx}: {lines[idx - 1]}" for idx in range(s_line, capped_end + 1)
        )
        wrapped = wrap_untrusted(
            "UNTRUSTED_REPO_CODE",
            numbered,
            file=canonical_path,
            lines=f"{s_line}-{capped_end}",
            total_lines=total,
        )
        note = (
            f" (capped to {MAX_LINES_PER_READ} lines; call again from L{capped_end + 1} if needed)"
            if was_capped
            else ""
        )
        return _truncate(f"Read {canonical_path} L{s_line}-{capped_end} of {total}{note}:\n{wrapped}")

    def get_commit_details(self, commit_sha_or_file: str, max_commits: int = 3) -> str:
        target = (commit_sha_or_file or "").strip()
        if not target:
            return "Error: pass a commit SHA or an allowed relative file path."

        if not self.repo_root.is_dir():
            return "Error: local repository directory is missing on disk."

        limit = max(1, min(int(max_commits), 5))
        try:
            repo = Repo(self.repo_root)
        except (InvalidGitRepositoryError, OSError) as exc:
            return f"Error opening git repository: {exc}"

        try:
            # Case 1: Target is a valid file path in the repo
            resolved = self._resolve_allowed_file(target)
            if resolved is not None:
                canonical_path, _ = resolved
                commits = list(repo.iter_commits(paths=canonical_path, max_count=limit))
                if not commits:
                    return f"No commits found in shallow history for {canonical_path}."

                sections: list[str] = [f"Recent commits touching {canonical_path} (up to {limit}):"]
                for commit in commits:
                    sha = commit.hexsha[:8]
                    date_str = commit.committed_datetime.strftime("%Y-%m-%d")
                    msg = (commit.message or "").strip().splitlines()[0][:140]
                    try:
                        patch = repo.git.show(
                            commit.hexsha,
                            "--stat",
                            "--unified=2",
                            "--",
                            canonical_path,
                        )
                    except GitCommandError:
                        patch = "(diff unavailable)"
                    sections.append(
                        f"\nCommit {sha} ({date_str}): {msg}\n{_truncate(patch, MAX_DIFF_CHARS // limit + 400)}"
                    )
                return _truncate(
                    wrap_untrusted("UNTRUSTED_GIT_DATA", "\n".join(sections), target=canonical_path)
                )

            # Case 2: Target is a commit SHA
            if not SAFE_GIT_REF_RE.match(target) or target.startswith("-"):
                return (
                    f"Error: {target!r} is neither an allowed file path nor a valid commit SHA."
                )

            try:
                commit = repo.commit(target)
                patch = repo.git.show(commit.hexsha, "--stat", "--unified=2")
            except (ValueError, GitCommandError) as exc:
                return f"Error inspecting commit {target!r}: {exc}"

            body = (
                f"Commit {commit.hexsha[:8]} ({commit.committed_datetime.strftime('%Y-%m-%d')})\n"
                f"Message: {(commit.message or '').strip()}\n\n"
                f"{_truncate(patch, MAX_DIFF_CHARS)}"
            )
            return _truncate(wrap_untrusted("UNTRUSTED_GIT_DATA", body, commit=commit.hexsha[:8]))
        finally:
            repo.close()

    def list_dependencies(self) -> str:
        return (
            f"Declared packages on this branch ({len(self.installed_packages)}): "
            f"{', '.join(self.installed_packages) or '(none detected)'}\n"
            f"Safe config/manifest files ({len(self.config_files)}): "
            f"{', '.join(self.config_files) or '(none detected)'}"
        )

    # ------------------------------------------------------------------------
    # Dispatcher & Gemini Function Declarations
    # ------------------------------------------------------------------------

    def execute_tool(self, name: str, args: dict[str, Any] | None) -> str:
        """Execute a tool strictly from the read-only allowlist."""
        safe_args = args if isinstance(args, dict) else {}
        try:
            if name == "search_code":
                return self.search_code(
                    query=str(safe_args.get("query", "")),
                    top_k=int(safe_args.get("top_k", 3)),
                )
            if name == "read_file_lines":
                return self.read_file_lines(
                    file_path=str(safe_args.get("file_path", "")),
                    start_line=int(safe_args.get("start_line", 1)),
                    end_line=int(safe_args.get("end_line", 100)),
                )
            if name == "get_commit_details":
                return self.get_commit_details(
                    commit_sha_or_file=str(safe_args.get("commit_sha_or_file", "")),
                    max_commits=int(safe_args.get("max_commits", 3)),
                )
            if name == "list_dependencies":
                return self.list_dependencies()
            return f"Error: unknown tool {name!r}."
        except Exception as exc:
            return f"Tool {name!r} failed cleanly: {type(exc).__name__}: {exc}"

    def get_gemini_tools(self) -> list[Any]:
        """Return plain top-level functions (no `self`) for google-genai schema extraction."""

        def search_code(query: str, top_k: int = 3) -> str:
            """Search the candidate's indexed codebase using hybrid semantic + BM25 search.
            Returns candidate code chunks with exact file paths and line ranges."""
            return self.search_code(query=query, top_k=top_k)

        def read_file_lines(file_path: str, start_line: int = 1, end_line: int = 100) -> str:
            """Read exact numbered lines from a source or safe config file in the repository
            (capped at 120 lines per call). Use after search_code or repo_map to verify real logic."""
            return self.read_file_lines(
                file_path=file_path, start_line=start_line, end_line=end_line
            )

        def get_commit_details(commit_sha_or_file: str, max_commits: int = 3) -> str:
            """Inspect recent commit messages and truncated diffs for a specific commit SHA
            or relative file path to understand architecture evolution and bug fixes."""
            return self.get_commit_details(
                commit_sha_or_file=commit_sha_or_file, max_commits=max_commits
            )

        def list_dependencies() -> str:
            """List all declared third-party packages (requirements.txt, pyproject.toml,
            package.json) and safe config files present on the inspected branch."""
            return self.list_dependencies()

        return [search_code, read_file_lines, get_commit_details, list_dependencies]