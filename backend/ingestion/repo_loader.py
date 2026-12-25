from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tomllib  # Built into Python 3.11+
from urllib.parse import urlparse
from uuid import uuid4

from git import Repo

from backend.config import settings

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "vendor",
}

ALLOWED_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
IGNORED_SUFFIXES = (".min.js", ".min.css", ".map", ".d.ts")

MAX_FILE_BYTES = 50 * 1024  # 50 KB cap per source file
MAX_FILES = 250             # Keeps prototype indexing fast
MAX_README_CHARS = 8000


@dataclass
class LoadedRepo:
    session_id: str
    repo_url: str
    repo_name: str
    local_path: Path
    default_branch: str
    source_files: list[str]
    installed_packages: list[str]
    readme_excerpt: str | None


def normalize_github_url(raw_url: str) -> tuple[str, str]:
    """Validate and normalize a public GitHub URL to (clone_url, owner/repo)."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("Please provide a valid public https://github.com/<owner>/<repo> URL.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include both owner and repository name.")

    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if not owner or not repo:
        raise ValueError("Invalid GitHub owner or repository name.")

    return f"https://github.com/{owner}/{repo}.git", f"{owner}/{repo}"


def _remove_readonly(func, path, _exc_info) -> None:
    """Windows helper: clear read-only flags on .git packfiles before deleting."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _clean_package_name(spec: str) -> str | None:
    line = spec.strip()
    if not line or line.startswith(("#", "-", "git+", "http://", "https://")):
        return None
    name = re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].strip().lower()
    return name or None


def _extract_requirements_txt(path: Path) -> set[str]:
    packages: set[str] = set()
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        pkg = _clean_package_name(line)
        if pkg:
            packages.add(pkg)
    return packages


def _extract_pyproject_toml(path: Path) -> set[str]:
    packages: set[str] = set()
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except Exception:
        return packages

    # PEP 621 dependencies
    for dep in data.get("project", {}).get("dependencies", []):
        pkg = _clean_package_name(dep)
        if pkg:
            packages.add(pkg)

    for group_deps in data.get("project", {}).get("optional-dependencies", {}).values():
        for dep in group_deps:
            pkg = _clean_package_name(dep)
            if pkg:
                packages.add(pkg)

    # Poetry dependencies
    poetry = data.get("tool", {}).get("poetry", {})
    for name in poetry.get("dependencies", {}):
        if name.lower() != "python":
            packages.add(name.lower())

    for group in poetry.get("group", {}).values():
        for name in group.get("dependencies", {}):
            if name.lower() != "python":
                packages.add(name.lower())

    return packages


def _extract_package_json(path: Path) -> set[str]:
    packages: set[str] = set()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
    except Exception:
        return packages

    for section in ("dependencies", "devDependencies"):
        deps = data.get(section)
        if isinstance(deps, dict):
            packages.update(k.lower() for k in deps.keys())
    return packages


def extract_installed_packages(repo_dir: Path) -> list[str]:
    """Scan repo root and common subfolders for Python/JS dependency manifests."""
    packages: set[str] = set()
    candidate_dirs = [repo_dir] + [
        repo_dir / sub
        for sub in ("backend", "frontend", "server", "client", "app", "api")
        if (repo_dir / sub).is_dir()
    ]

    for directory in candidate_dirs:
        for req_file in directory.glob("requirements*.txt"):
            packages.update(_extract_requirements_txt(req_file))

        pyproject = directory / "pyproject.toml"
        if pyproject.is_file():
            packages.update(_extract_pyproject_toml(pyproject))

        pkg_json = directory / "package.json"
        if pkg_json.is_file():
            packages.update(_extract_package_json(pkg_json))

    return sorted(packages)


def collect_source_files(repo_dir: Path) -> list[str]:
    """Walk the repo, prune junk directories, and return sorted POSIX relative paths."""
    collected: list[str] = []

    for current_root, dirnames, filenames in os.walk(repo_dir):
        # Prune ignored folders in-place so os.walk never enters them
        dirnames[:] = [d for d in sorted(dirnames) if d not in IGNORED_DIRS]
        root_path = Path(current_root)

        for filename in sorted(filenames):
            if filename.endswith(IGNORED_SUFFIXES):
                continue

            full_path = root_path / filename
            if full_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            try:
                if full_path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue

            rel_path = full_path.relative_to(repo_dir).as_posix()
            collected.append(rel_path)

            if len(collected) >= MAX_FILES:
                return collected

    return collected


def _clean_readme(text: str) -> str:
    """Remove badge/image clutter so architecture and design sections fit in budget."""
    # Remove linked badges like [![Build](https://...)](https://...)
    cleaned = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", text)
    # Remove standalone Markdown images ![alt](url)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    # Remove raw HTML <img> tags often used in GitHub header banners
    cleaned = re.sub(r"<img\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
    # Collapse 3+ consecutive blank lines into at most 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def read_readme_excerpt(repo_dir: Path) -> str | None:
    for name in ("README.md", "readme.md", "README.MD", "Readme.md"):
        candidate = repo_dir / name
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8-sig", errors="ignore")
            cleaned = _clean_readme(raw)
            if len(cleaned) <= MAX_README_CHARS:
                return cleaned or None
            return cleaned[:MAX_README_CHARS].rstrip() + "\n... [README truncated]"
    return None


def load_repo(
    raw_url: str,
    session_id: str | None = None,
    depth: int = 100,
    branch: str | None = None,
) -> LoadedRepo:
    clone_url, repo_name = normalize_github_url(raw_url)
    sid = session_id or str(uuid4())

    base_temp = settings.resolved_temp_repos_dir
    base_temp.mkdir(parents=True, exist_ok=True)
    dest_dir = base_temp / sid

    if dest_dir.exists():
        shutil.rmtree(dest_dir, onerror=_remove_readonly)

    clone_kwargs: dict[str, object] = {"depth": depth, "single_branch": True}
    if branch and branch.strip():
        clone_kwargs["branch"] = branch.strip()

    repo = Repo.clone_from(clone_url, dest_dir, **clone_kwargs)
    try:
        default_branch = repo.active_branch.name
    except TypeError:
        default_branch = branch.strip() if branch and branch.strip() else "HEAD"
    finally:
        repo.close()

    source_files = collect_source_files(dest_dir)
    installed_packages = extract_installed_packages(dest_dir)
    readme_excerpt = read_readme_excerpt(dest_dir)

    return LoadedRepo(
        session_id=sid,
        repo_url=clone_url,
        repo_name=repo_name,
        local_path=dest_dir,
        default_branch=default_branch,
        source_files=source_files,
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
    print(f"\nLoaded: {loaded.repo_name} (branch: {loaded.default_branch})")
    print(f"Session ID: {loaded.session_id}")
    print(f"Local path: {loaded.local_path.as_posix()}")
    print(f"Source files ({len(loaded.source_files)}):")
    for f in loaded.source_files[:15]:
        print(f"  - {f}")
    if len(loaded.source_files) > 15:
        print(f"  ... and {len(loaded.source_files) - 15} more")
    print(f"\nInstalled packages ({len(loaded.installed_packages)}):")
    print("  ", loaded.installed_packages[:25])