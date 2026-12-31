from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tomllib
from urllib.parse import urlparse
from uuid import uuid4

from git import Repo

from backend.config import settings

ALLOWED_SOURCE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
}

IGNORED_DIRS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".cache",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "site-packages",
    "vendor",
    "target",
    "out",
    ".idea",
    ".vscode",
}

SKIPPED_SUFFIXES = (".min.js", ".min.mjs", ".min.cjs", ".bundle.js", ".d.ts")

MAX_FILE_BYTES = 100_000
MAX_SOURCE_FILES = 250
MAX_CONFIG_FILE_BYTES = 50_000
MAX_CONFIG_FILES = 30
MAX_README_CHARS = 8000
CLONE_TIMEOUT_SECONDS = 45

SAFE_CONFIG_EXACT_NAMES = {
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "makefile",
    "pyproject.toml",
    "package.json",
    "tsconfig.json",
    "alembic.ini",
    "procfile",
}

SAFE_CONFIG_EXTENSIONS = {".sql", ".prisma"}

# Zero-width spaces, BOM, bidi overrides, and Unicode tag characters used in hidden prompt injections
INVISIBLE_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\U000e0000-\U000e007f]"
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
GIT_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


@dataclass
class LoadedRepo:
    session_id: str
    repo_url: str
    repo_name: str
    local_path: Path
    default_branch: str
    commit_sha: str
    source_files: list[str]
    config_files: list[str]
    installed_packages: list[str]
    readme_excerpt: str | None


def sanitize_untrusted_text(text: str, strip_html_comments: bool = True) -> str:
    """Strip invisible/bidi Unicode spoofing chars and optional HTML comments from untrusted text."""
    cleaned = INVISIBLE_UNICODE_RE.sub("", text)
    if strip_html_comments:
        cleaned = HTML_COMMENT_RE.sub("", cleaned)
    return cleaned


def _remove_readonly(func, path, _exc_info) -> None:
    """Allow shutil.rmtree to remove read-only .git object/pack files on Windows."""
    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass
    func(path)


def _cleanup_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onerror=_remove_readonly)


def _is_safe_repo_file(file_path: Path, repo_root: Path) -> bool:
    """Reject symlinks and any path resolving outside the cloned repository root."""
    if file_path.is_symlink():
        return False
    try:
        resolved = file_path.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_file() and resolved.is_relative_to(repo_root)


def normalize_github_url(raw_url: str) -> tuple[str, str]:
    """Validate and normalize a public GitHub repository URL (SSRF-safe allowlist)."""
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme != "https" or parsed.netloc.lower() not in ("github.com", "www.github.com"):
        raise ValueError(
            "Only public https://github.com/<owner>/<repo> URLs are supported."
        )

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include both owner and repository name.")

    owner = parts[0]
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]

    for segment in (owner, repo):
        if segment in (".", "..") or not GITHUB_SEGMENT_RE.match(segment):
            raise ValueError(f"Invalid GitHub repository identifier: {segment!r}")

    normalized_url = f"https://github.com/{owner}/{repo}"
    repo_name = f"{owner}/{repo}"
    return normalized_url, repo_name


def normalize_branch_name(branch: str | None) -> str | None:
    """Validate an optional Git branch name to prevent CLI flag injection."""
    if branch is None:
        return None
    cleaned = branch.strip()
    if not cleaned:
        return None
    if (
        len(cleaned) > 120
        or cleaned.startswith(("-", "/"))
        or cleaned.endswith("/")
        or ".." in cleaned
        or "@{" in cleaned
        or not GIT_BRANCH_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid Git branch name: {branch!r}")
    return cleaned


def collect_source_files(repo_dir: Path) -> list[str]:
    """Collect safe Python/JS/TS source files within size and file-count budgets."""
    repo_root = repo_dir.resolve()
    collected: list[str] = []

    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".git")
        )
        for fname in sorted(files):
            lower = fname.lower()
            if lower.endswith(SKIPPED_SUFFIXES):
                continue
            if Path(lower).suffix not in ALLOWED_SOURCE_EXTENSIONS:
                continue

            full_path = Path(root) / fname
            if not _is_safe_repo_file(full_path, repo_root):
                continue

            try:
                size = full_path.stat().st_size
            except OSError:
                continue

            if size == 0 or size > MAX_FILE_BYTES:
                continue

            rel_path = full_path.relative_to(repo_dir).as_posix()
            collected.append(rel_path)
            if len(collected) >= MAX_SOURCE_FILES:
                return collected

    return collected


def collect_config_files(repo_dir: Path) -> list[str]:
    """Collect safe non-code infra/schema/manifest files (strictly excluding .env and lockfiles)."""
    repo_root = repo_dir.resolve()
    collected: list[str] = []

    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".git")
        )
        for fname in sorted(files):
            lower = fname.lower()
            if lower.startswith(".env"):
                continue

            is_req = lower.startswith("requirements") and lower.endswith(".txt")
            is_exact = lower in SAFE_CONFIG_EXACT_NAMES
            is_ext = Path(lower).suffix in SAFE_CONFIG_EXTENSIONS
            if not (is_req or is_exact or is_ext):
                continue

            full_path = Path(root) / fname
            if not _is_safe_repo_file(full_path, repo_root):
                continue

            try:
                size = full_path.stat().st_size
            except OSError:
                continue

            if size == 0 or size > MAX_CONFIG_FILE_BYTES:
                continue

            rel_path = full_path.relative_to(repo_dir).as_posix()
            collected.append(rel_path)
            if len(collected) >= MAX_CONFIG_FILES:
                return collected

    return collected


def _parse_python_requirement_name(spec: str) -> str | None:
    line = spec.split("#", 1)[0].strip()
    if not line or line.startswith(("-", "git+", "http://", "https://", ".")):
        return None
    pkg = re.split(r"[<>=!~;\[@\s]", line, maxsplit=1)[0].strip().lower()
    if not pkg or not re.match(r"^[a-z0-9_.-]+$", pkg):
        return None
    return pkg


def extract_installed_packages(repo_dir: Path) -> list[str]:
    """Extract declared dependencies from requirements*.txt, pyproject.toml, and package.json."""
    repo_root = repo_dir.resolve()
    packages: set[str] = set()

    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".git")
        )
        for fname in sorted(files):
            lower = fname.lower()
            full_path = Path(root) / fname

            if lower.startswith("requirements") and lower.endswith(".txt"):
                if not _is_safe_repo_file(full_path, repo_root):
                    continue
                try:
                    content = full_path.read_text(encoding="utf-8-sig", errors="ignore")
                except OSError:
                    continue
                for line in content.splitlines():
                    pkg = _parse_python_requirement_name(line)
                    if pkg:
                        packages.add(pkg)

            elif lower == "pyproject.toml":
                if not _is_safe_repo_file(full_path, repo_root):
                    continue
                try:
                    data = tomllib.loads(
                        full_path.read_text(encoding="utf-8-sig", errors="ignore")
                    )
                except (OSError, tomllib.TOMLDecodeError):
                    continue

                project = data.get("project")
                if isinstance(project, dict):
                    deps = project.get("dependencies")
                    if isinstance(deps, list):
                        for spec in deps:
                            if isinstance(spec, str):
                                pkg = _parse_python_requirement_name(spec)
                                if pkg:
                                    packages.add(pkg)

                    opt_deps = project.get("optional-dependencies")
                    if isinstance(opt_deps, dict):
                        for group_specs in opt_deps.values():
                            if isinstance(group_specs, list):
                                for spec in group_specs:
                                    if isinstance(spec, str):
                                        pkg = _parse_python_requirement_name(spec)
                                        if pkg:
                                            packages.add(pkg)

                poetry = data.get("tool", {}).get("poetry")
                if isinstance(poetry, dict):
                    for key in ("dependencies", "dev-dependencies"):
                        p_deps = poetry.get(key)
                        if isinstance(p_deps, dict):
                            for name in p_deps.keys():
                                clean = str(name).strip().lower()
                                if clean and clean != "python":
                                    packages.add(clean)

            elif lower == "package.json":
                if not _is_safe_repo_file(full_path, repo_root):
                    continue
                try:
                    data = json.loads(
                        full_path.read_text(encoding="utf-8-sig", errors="ignore")
                    )
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict):
                    for section in ("dependencies", "devDependencies"):
                        deps = data.get(section)
                        if isinstance(deps, dict):
                            for name in deps.keys():
                                clean = str(name).strip().lower()
                                if clean:
                                    packages.add(clean)

    return sorted(packages)


def _clean_readme(text: str) -> str:
    """Remove hidden HTML comments, invisible Unicode, and badge/image clutter."""
    cleaned = sanitize_untrusted_text(text, strip_html_comments=True)
    cleaned = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"<img\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def read_readme_excerpt(repo_dir: Path) -> str | None:
    repo_root = repo_dir.resolve()
    for name in ("README.md", "readme.md", "README.MD", "Readme.md"):
        candidate = repo_dir / name
        if _is_safe_repo_file(candidate, repo_root):
            try:
                raw = candidate.read_text(encoding="utf-8-sig", errors="ignore")
            except OSError:
                return None
            cleaned = _clean_readme(raw)
            if len(cleaned) <= MAX_README_CHARS:
                return cleaned or None
            return cleaned[:MAX_README_CHARS].rstrip() + "\n... [README truncated]"
    return None


def _safe_git_clone(
    clone_url: str,
    dest_dir: Path,
    repo_name: str,
    depth: int,
    branch: str | None,
) -> None:
    """Run a hardened, timeout-bounded shallow git clone without enabling symlinks or hooks."""
    cmd = [
        "git",
        "-c", "protocol.file.allow=never",
        "-c", "core.hooksPath=.git/disabled-hooks",
        "clone",
        "--depth", str(depth),
        "--single-branch",
        "--no-recurse-submodules",
        "-c", "core.symlinks=false",
        "-c", "core.hooksPath=.git/disabled-hooks",
    ]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend(["--", clone_url, str(dest_dir)])

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    try:
        subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=CLONE_TIMEOUT_SECONDS,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        _cleanup_dir(dest_dir)
        raise TimeoutError(
            f"Cloning {repo_name} timed out after {CLONE_TIMEOUT_SECONDS}s."
        ) from exc
    except subprocess.CalledProcessError as exc:
        _cleanup_dir(dest_dir)
        detail = (exc.stderr or exc.stdout or "unknown git error").strip()
        raise RuntimeError(f"Failed to clone {repo_name}: {detail[:300]}") from exc


def load_repo(
    raw_url: str,
    session_id: str | None = None,
    depth: int = 100,
    branch: str | None = None,
) -> LoadedRepo:
    clone_url, repo_name = normalize_github_url(raw_url)
    clean_branch = normalize_branch_name(branch)
    sid = session_id or str(uuid4())

    base_temp = settings.resolved_temp_repos_dir
    base_temp.mkdir(parents=True, exist_ok=True)
    dest_dir = base_temp / sid

    _cleanup_dir(dest_dir)
    _safe_git_clone(
        clone_url=clone_url,
        dest_dir=dest_dir,
        repo_name=repo_name,
        depth=depth,
        branch=clean_branch,
    )

    repo = Repo(dest_dir)
    try:
        commit_sha = repo.head.commit.hexsha
        try:
            default_branch = repo.active_branch.name
        except TypeError:
            default_branch = clean_branch or "HEAD"
    finally:
        repo.close()

    source_files = collect_source_files(dest_dir)
    config_files = collect_config_files(dest_dir)
    installed_packages = extract_installed_packages(dest_dir)
    readme_excerpt = read_readme_excerpt(dest_dir)

    return LoadedRepo(
        session_id=sid,
        repo_url=clone_url,
        repo_name=repo_name,
        local_path=dest_dir,
        default_branch=default_branch,
        commit_sha=commit_sha,
        source_files=source_files,
        config_files=config_files,
        installed_packages=installed_packages,
        readme_excerpt=readme_excerpt,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m backend.ingestion.repo_loader <github_url> [branch]")
        raise SystemExit(1)

    target_branch = sys.argv[2] if len(sys.argv) >= 3 else None
    loaded = load_repo(sys.argv[1], branch=target_branch)
    print(
        f"\nLoaded: {loaded.repo_name} "
        f"(branch: {loaded.default_branch}, commit: {loaded.commit_sha[:8]})"
    )
    print(f"Session ID: {loaded.session_id}")
    print(f"Local path: {loaded.local_path.as_posix()}")
    print(f"Source files ({len(loaded.source_files)}):")
    for f in loaded.source_files[:15]:
        print(f"  - {f}")
    if len(loaded.source_files) > 15:
        print(f"  ... and {len(loaded.source_files) - 15} more")
    print(f"\nConfig files ({len(loaded.config_files)}):")
    print("  ", loaded.config_files[:15])
    print(f"\nInstalled packages ({len(loaded.installed_packages)}):")
    print("  ", loaded.installed_packages[:25])
    print(f"\nREADME chars: {len(loaded.readme_excerpt) if loaded.readme_excerpt else 0}")