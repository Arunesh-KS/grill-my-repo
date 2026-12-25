from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import posixpath
import re
from typing import Iterable
import sys
from tree_sitter import Node

from backend.ingestion.ast_chunker import (
    CodeChunk,
    chunk_repository,
    get_language_for_path,
    get_ts_parser,
    node_text,
    read_normalized_bytes,
)

JS_TS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")

ENTRYPOINT_FILENAMES = {
    "main.py",
    "app.py",
    "server.py",
    "cli.py",
    "wsgi.py",
    "asgi.py",
    "index.ts",
    "index.tsx",
    "main.ts",
    "main.tsx",
    "app.ts",
    "app.tsx",
    "server.ts",
    "index.js",
    "server.js",
}

NODE_BUILTIN_MODULES = {
    "assert", "buffer", "child_process", "cluster", "crypto", "dgram", "dns",
    "events", "fs", "http", "http2", "https", "net", "os", "path", "perf_hooks",
    "process", "querystring", "readline", "stream", "string_decoder", "timers",
    "tls", "tty", "url", "util", "v8", "vm", "worker_threads", "zlib",
}

STDLIB_NOISE_MODULES = {
    "__future__", "abc", "collections", "contextlib", "copy", "dataclasses",
    "datetime", "decimal", "enum", "functools", "inspect", "itertools", "json",
    "logging", "math", "operator", "os", "pathlib", "pprint", "random", "re",
    "shutil", "stat", "string", "sys", "textwrap", "time", "traceback", "types",
    "typing", "typing_extensions", "uuid", "warnings",
}

API_ROUTE_PATTERN = re.compile(
    r"(@\w+\.(?:get|post|put|delete|patch|options|head|websocket|route)\s*\("
    r"|\b(?:FastAPI|APIRouter|Blueprint)\s*\("
    r"|\b(?:app|router)\.(?:get|post|put|delete|patch|use)\s*\()",
    re.MULTILINE,
)

DATA_MODEL_PATTERN = re.compile(
    r"(\(\s*(?:BaseModel|SQLModel|TypedDict|Enum|IntEnum|StrEnum)\b"
    r"|@dataclass\b)",
    re.MULTILINE,
)

PART_SUFFIX_RE = re.compile(r"\s*\(part\s+\d+\)$")
HEADER_SUFFIX_RE = re.compile(r"\s*\(header\)$")


@dataclass
class SymbolEntry:
    name: str
    symbol_type: str  # "class" | "function" | "method" | "interface" | "type"
    parent_name: str | None
    start_line: int
    end_line: int
    signature: str
    decorators: list[str] = field(default_factory=list)


@dataclass
class FileSummary:
    file_path: str
    language: str
    line_count: int
    roles: list[str] = field(default_factory=list)
    internal_imports: list[str] = field(default_factory=list)
    imported_by: list[str] = field(default_factory=list)
    external_imports: list[str] = field(default_factory=list)
    third_party_count: int = 0
    symbols: list[SymbolEntry] = field(default_factory=list)
    importance_score: float = 0.0


@dataclass
class RepoMap:
    total_files: int
    total_symbols: int
    files: list[FileSummary]
    hub_files: list[tuple[str, int]]  # (file_path, imported_by_count)


def _walk(node: Node) -> Iterable[Node]:
    yield node
    for child in node.children:
        yield from _walk(child)


def _is_test_file(rel_path: str) -> bool:
    parts = [p.lower() for p in Path(rel_path).parts]
    name = parts[-1] if parts else ""
    if any(p in ("test", "tests", "__tests__") for p in parts[:-1]):
        return True
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or ".test." in name
        or ".spec." in name
    )


def _build_python_module_index(valid_files: set[str]) -> dict[str, str]:
    """Map dotted Python module names (e.g., 'backend.db.models' or 'schema') to repo paths."""
    index: dict[str, str] = {}
    for rel_path in sorted(valid_files):
        if not rel_path.endswith(".py"):
            continue

        candidates = [rel_path]
        if rel_path.startswith("src/"):
            candidates.append(rel_path[4:])

        for path_variant in candidates:
            if path_variant.endswith("/__init__.py"):
                dotted = path_variant[: -len("/__init__.py")].replace("/", ".")
            elif path_variant == "__init__.py":
                continue
            else:
                dotted = path_variant[:-3].replace("/", ".")

            if dotted and dotted not in index:
                index[dotted] = rel_path
    return index


def _extract_python_imports(root: Node, source_bytes: bytes) -> list[tuple[str, list[str]]]:
    """Return list of (base_module, imported_names) from real Python import AST nodes."""
    imports: list[tuple[str, list[str]]] = []

    for node in _walk(root):
        if node.type not in ("import_statement", "import_from_statement"):
            continue

        raw = node_text(node, source_bytes)
        # Strip inline comments per line before collapsing multiline parenthesized imports
        cleaned_lines = [ln.split("#", 1)[0].strip() for ln in raw.splitlines()]
        stmt = " ".join(ln for ln in cleaned_lines if ln)
        stmt = stmt.replace("(", " ").replace(")", " ").replace("\\", " ")
        stmt = re.sub(r"\s+", " ", stmt).strip()

        if node.type == "import_statement" and stmt.startswith("import "):
            for part in stmt[len("import ") :].split(","):
                mod = part.split(" as ", 1)[0].strip()
                if mod:
                    imports.append((mod, []))
        elif node.type == "import_from_statement":
            match = re.match(r"^from\s+(\.*[\w.]*)\s+import\s+(.+)$", stmt)
            if match:
                base_mod = match.group(1).strip()
                names = [
                    p.split(" as ", 1)[0].strip()
                    for p in match.group(2).split(",")
                    if p.strip()
                ]
                imports.append((base_mod, names))

    return imports


def _resolve_python_imports(
    current_file: str,
    raw_imports: list[tuple[str, list[str]]],
    module_index: dict[str, str],
) -> tuple[list[str], list[str]]:
    internal: set[str] = set()
    external: set[str] = set()

    current_dir_parts = [p for p in posixpath.dirname(current_file).split("/") if p]

    for base_mod, names in raw_imports:
        matched_internal = False

        if base_mod.startswith("."):
            dots = len(base_mod) - len(base_mod.lstrip("."))
            remainder = base_mod[dots:]
            up_levels = dots - 1
            if up_levels <= len(current_dir_parts):
                base_parts = (
                    current_dir_parts[: len(current_dir_parts) - up_levels]
                    if up_levels > 0
                    else list(current_dir_parts)
                )
                if remainder:
                    base_parts.extend(remainder.split("."))
                candidate_base = ".".join(base_parts)

                if candidate_base in module_index:
                    internal.add(module_index[candidate_base])
                    matched_internal = True

                for name in names:
                    if name == "*":
                        continue
                    sub_candidate = f"{candidate_base}.{name}" if candidate_base else name
                    if sub_candidate in module_index:
                        internal.add(module_index[sub_candidate])
                        matched_internal = True
        else:
            if base_mod in module_index:
                internal.add(module_index[base_mod])
                matched_internal = True

            for name in names:
                if name == "*":
                    continue
                sub_candidate = f"{base_mod}.{name}"
                if sub_candidate in module_index:
                    internal.add(module_index[sub_candidate])
                    matched_internal = True

            if not matched_internal and base_mod:
                external.add(base_mod)

    internal.discard(current_file)
    return sorted(internal), sorted(external)


def _extract_js_ts_imports(root: Node, source_bytes: bytes) -> list[str]:
    """Return raw import/require module specifiers from JS/TS/TSX AST nodes."""
    specs: list[str] = []

    for node in _walk(root):
        if node.type in ("import_statement", "export_statement"):
            raw = node_text(node, source_bytes)
            for match in re.finditer(r"""(?:from\s+|import\s+)['"]([^'"]+)['"]""", raw):
                specs.append(match.group(1).strip())
        elif node.type == "call_expression":
            raw = node_text(node, source_bytes)
            match = re.match(r"""^require\s*\(\s*['"]([^'"]+)['"]\s*\)$""", raw.strip())
            if match:
                specs.append(match.group(1).strip())

    return specs


def _resolve_js_ts_candidate(base_path: str, valid_files: set[str]) -> str | None:
    if base_path in valid_files:
        return base_path

    # Handle TS ESM imports that reference './foo.js' when the source file is './foo.ts'
    stem = base_path
    for ext in JS_TS_EXTENSIONS:
        if base_path.endswith(ext):
            stem = base_path[: -len(ext)]
            break

    for ext in JS_TS_EXTENSIONS:
        candidate = f"{stem}{ext}"
        if candidate in valid_files:
            return candidate
    for ext in JS_TS_EXTENSIONS:
        candidate = f"{stem}/index{ext}"
        if candidate in valid_files:
            return candidate
    return None


def _resolve_js_ts_imports(
    current_file: str,
    specs: list[str],
    valid_files: set[str],
) -> tuple[list[str], list[str]]:
    internal: set[str] = set()
    external: set[str] = set()
    base_dir = posixpath.dirname(current_file)

    for spec in specs:
        if not spec:
            continue
        if spec.startswith("."):
            joined = posixpath.normpath(posixpath.join(base_dir, spec))
            resolved = _resolve_js_ts_candidate(joined, valid_files)
            if resolved and resolved != current_file:
                internal.add(resolved)
        elif spec.startswith("@/"):
            rest = spec[2:]
            resolved = _resolve_js_ts_candidate(f"src/{rest}", valid_files) or _resolve_js_ts_candidate(
                rest, valid_files
            )
            if resolved and resolved != current_file:
                internal.add(resolved)
        else:
            external.add(spec)

    return sorted(internal), sorted(external)


def _extract_signature(raw_code: str, language: str, max_len: int = 135) -> tuple[list[str], str]:
    """Extract up to 2 leading decorators and a compact single-line signature header."""
    lines = raw_code.splitlines()
    decorators: list[str] = []
    idx = 0

    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*")):
            idx += 1
            continue
        if stripped.startswith("@"):
            decorators.append(stripped[:90])
            idx += 1
            continue
        break

    sig_parts: list[str] = []
    for line in lines[idx : idx + 5]:
        stripped = line.strip()
        if not stripped:
            break
        sig_parts.append(stripped)
        if language == "python":
            if stripped.endswith(":"):
                break
        else:
            if "{" in stripped or "=>" in stripped or stripped.endswith(";"):
                break

    signature = " ".join(sig_parts)
    signature = re.sub(r"\s+", " ", signature).strip()
    if language != "python" and "{" in signature:
        signature = signature.split("{", 1)[0].strip()
    if len(signature) > max_len:
        signature = signature[: max_len - 3].rstrip() + "..."

    return decorators[:2], signature


def _collect_file_symbols(chunks: list[CodeChunk]) -> list[SymbolEntry]:
    """Merge windowed chunks back into intact symbols and attach clean signatures."""
    merged: dict[tuple[str, str], dict] = {}

    for chunk in chunks:
        if chunk.symbol_type in ("module_top_level", "file_window"):
            continue

        if chunk.symbol_type == "class_header":
            base_name = chunk.parent_name or HEADER_SUFFIX_RE.sub("", chunk.symbol_name)
            sym_type = "class"
            parent_name = None
        else:
            base_name = PART_SUFFIX_RE.sub("", chunk.symbol_name)
            sym_type = chunk.symbol_type
            parent_name = chunk.parent_name

        key = (sym_type, base_name)
        existing = merged.get(key)
        if existing is None:
            decorators, signature = _extract_signature(chunk.raw_code, chunk.language)
            merged[key] = {
                "name": base_name,
                "symbol_type": sym_type,
                "parent_name": parent_name,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "signature": signature or base_name,
                "decorators": decorators,
            }
        else:
            if chunk.start_line < existing["start_line"]:
                decorators, signature = _extract_signature(chunk.raw_code, chunk.language)
                existing["start_line"] = chunk.start_line
                existing["signature"] = signature or existing["signature"]
                existing["decorators"] = decorators
            existing["end_line"] = max(existing["end_line"], chunk.end_line)

    # Expand split class_header end_line to cover all its methods
    for entry in merged.values():
        if entry["symbol_type"] == "method" and entry["parent_name"]:
            cls_key = ("class", entry["parent_name"])
            if cls_key in merged:
                merged[cls_key]["end_line"] = max(merged[cls_key]["end_line"], entry["end_line"])

    symbols = [SymbolEntry(**data) for data in merged.values()]
    symbols.sort(key=lambda s: (s.start_line, s.end_line))
    return symbols

def _split_external_deps(language: str, external_imports: list[str]) -> tuple[list[str], list[str]]:
    """Separate third-party packages from notable stdlib imports (dropping pure utility noise)."""
    third_party: list[str] = []
    notable_stdlib: list[str] = []

    for mod in external_imports:
        if language == "python":
            root_pkg = mod.split(".", 1)[0]
            if root_pkg in sys.stdlib_module_names:
                if root_pkg not in STDLIB_NOISE_MODULES:
                    notable_stdlib.append(mod)
            else:
                third_party.append(mod)
        else:
            clean = mod.removeprefix("node:")
            root_pkg = clean.split("/", 1)[0]
            if mod.startswith("node:") or root_pkg in NODE_BUILTIN_MODULES:
                if root_pkg not in ("path", "os", "util", "events", "assert", "timers"):
                    notable_stdlib.append(mod)
            else:
                third_party.append(mod)

    return sorted(set(third_party)), sorted(set(notable_stdlib))
def _detect_roles(
    rel_path: str,
    text: str,
    symbols: list[SymbolEntry],
) -> list[str]:
    """Assign neutral architectural role tags (not quality judgments)."""
    roles: list[str] = []
    filename = Path(rel_path).name.lower()

    if _is_test_file(rel_path):
        roles.append("tests")

    if filename in ENTRYPOINT_FILENAMES or 'if __name__ == "__main__"' in text or "if __name__ == '__main__'" in text:
        roles.append("entrypoint")

    if API_ROUTE_PATTERN.search(text):
        roles.append("api_routes")

    has_ts_types = any(s.symbol_type in ("interface", "type") for s in symbols)
    if has_ts_types or DATA_MODEL_PATTERN.search(text):
        roles.append("data_models")

    return roles
def build_repo_map(
    local_repo_path: Path,
    source_files: Iterable[str],
    chunks: list[CodeChunk] | None = None,
    session_id: str = "local",
) -> RepoMap:
    """Build a structural architecture map (imports, hub centrality, roles, and symbols)."""
    file_list = list(source_files)
    valid_files = set(file_list)
    module_index = _build_python_module_index(valid_files)

    if chunks is None:
        chunks = chunk_repository(local_repo_path, file_list, session_id=session_id)

    chunks_by_file: dict[str, list[CodeChunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_file[chunk.file_path].append(chunk)

    summaries: dict[str, FileSummary] = {}
    imported_by_map: dict[str, set[str]] = defaultdict(set)

    for rel_path in file_list:
        language = get_language_for_path(rel_path)
        if language is None:
            continue

        source_bytes = read_normalized_bytes(local_repo_path / rel_path)
        if source_bytes is None:
            continue

        text = source_bytes.decode("utf-8", errors="ignore")
        line_count = len(text.split("\n")) if text else 0

        parser = get_ts_parser(language)
        tree = parser.parse(source_bytes)

        if language == "python":
            raw_imports = _extract_python_imports(tree.root_node, source_bytes)
            internal_imports, external_imports = _resolve_python_imports(
                rel_path, raw_imports, module_index
            )
        else:
            raw_specs = _extract_js_ts_imports(tree.root_node, source_bytes)
            internal_imports, external_imports = _resolve_js_ts_imports(
                rel_path, raw_specs, valid_files
            )

        third_party_deps, notable_stdlib = _split_external_deps(language, external_imports)
        ordered_external = third_party_deps + notable_stdlib

        for target in internal_imports:
            imported_by_map[target].add(rel_path)

        symbols = _collect_file_symbols(chunks_by_file.get(rel_path, []))
        roles = _detect_roles(rel_path, text, symbols)

        summaries[rel_path] = FileSummary(
            file_path=rel_path,
            language=language,
            line_count=line_count,
            roles=roles,
            internal_imports=internal_imports,
            external_imports=ordered_external,
            third_party_count=len(third_party_deps),
            symbols=symbols,
        )

    # Populate reverse dependency counts and rank by architectural centrality
    for rel_path, summary in summaries.items():
        summary.imported_by = sorted(imported_by_map.get(rel_path, set()))

        role_bonus = 0.0
        for role in summary.roles:
            if role in ("entrypoint", "api_routes"):
                role_bonus += 15.0
            elif role == "data_models":
                role_bonus += 10.0
            elif role == "tests":
                role_bonus -= 25.0

        summary.importance_score = (
            len(summary.imported_by) * 20.0
            + len(summary.internal_imports) * 5.0
            + min(summary.third_party_count, 5) * 3.0
            + min(len(summary.symbols), 15) * 2.0
            + role_bonus
        )

    ordered_files = sorted(
        summaries.values(),
        key=lambda f: (-f.importance_score, f.file_path),
    )

    hub_files = [
        (f.file_path, len(f.imported_by))
        for f in sorted(ordered_files, key=lambda x: (-len(x.imported_by), x.file_path))
        if len(f.imported_by) > 0
    ]

    total_symbols = sum(len(f.symbols) for f in ordered_files)
    return RepoMap(
        total_files=len(ordered_files),
        total_symbols=total_symbols,
        files=ordered_files,
        hub_files=hub_files,
    )

def render_repo_map(repo_map: RepoMap, max_chars: int = 9000) -> str:
    """Render a concise, prompt-ready architectural map within a strict character budget."""
    lines: list[str] = [
        f"REPO ARCHITECTURE MAP ({repo_map.total_files} source files, {repo_map.total_symbols} symbols)",
    ]

    if repo_map.hub_files:
        hub_str = ", ".join(f"{path} (imported by {cnt})" for path, cnt in repo_map.hub_files[:6])
        lines.append(f"Core Hub Files: {hub_str}")

    lines.append("")
    current_len = sum(len(ln) + 1 for ln in lines)
    omitted_files: list[FileSummary] = []

    for f in repo_map.files:
        block: list[str] = []
        role_str = f" [{', '.join(f.roles)}]" if f.roles else ""
        block.append(f"## {f.file_path} ({f.language}, {f.line_count}L){role_str}")

        if f.internal_imports:
            block.append(f"  imports: {', '.join(f.internal_imports[:8])}")
        if f.imported_by:
            block.append(f"  imported_by: {', '.join(f.imported_by[:8])}")
        if f.external_imports:
            ext_preview = ", ".join(f.external_imports[:10])
            if len(f.external_imports) > 10:
                ext_preview += f", +{len(f.external_imports) - 10} more"
            block.append(f"  external_deps: {ext_preview}")

        # Group methods visually underneath their parent class when split
        methods_by_class: dict[str, list[SymbolEntry]] = defaultdict(list)
        top_symbols: list[SymbolEntry] = []
        for sym in f.symbols:
            if sym.symbol_type == "method" and sym.parent_name:
                methods_by_class[sym.parent_name].append(sym)
            else:
                top_symbols.append(sym)

        for sym in top_symbols:
            dec_prefix = f"{' '.join(sym.decorators)} " if sym.decorators else ""
            block.append(f"  - L{sym.start_line}-{sym.end_line}: {dec_prefix}{sym.signature}")
            for method in methods_by_class.get(sym.name, []):
                m_dec = f"{' '.join(method.decorators)} " if method.decorators else ""
                block.append(f"      - L{method.start_line}-{method.end_line}: {m_dec}{method.signature}")

        block.append("")
        block_text = "\n".join(block)

        if current_len + len(block_text) + 1 > max_chars:
            omitted_files.append(f)
            continue

        lines.append(block_text)
        current_len += len(block_text) + 1

    if omitted_files:
        lines.append(f"## Remaining files ({len(omitted_files)} compact summaries):")
        for f in omitted_files:
            role_str = f" [{', '.join(f.roles)}]" if f.roles else ""
            lines.append(f"  - {f.file_path} ({f.line_count}L, {len(f.symbols)} symbols){role_str}")

    return "\n".join(lines).rstrip()