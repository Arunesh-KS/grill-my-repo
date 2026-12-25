from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from uuid import NAMESPACE_URL, uuid5

import tree_sitter_javascript as ts_js
import tree_sitter_python as ts_python
import tree_sitter_typescript as ts_ts
from tree_sitter import Language, Node, Parser

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}

# Chunk sizing knobs (tuned for local CPU embeddings with ~512-token windows)
CLASS_FULL_CHUNK_MAX_LINES = 80   # Keep small Pydantic/SQLModel classes intact
MAX_CHUNK_LINES = 120             # Window oversized functions/classes past this
WINDOW_SIZE_LINES = 90
WINDOW_OVERLAP_LINES = 15
MIN_TOP_LEVEL_LINES = 5           # Skip tiny leftover fragments (e.g., 1 blank import)

_PARSER_CACHE: dict[str, Parser] = {}
_LANGUAGE_FACTORIES = {
    "python": ts_python.language,
    "javascript": ts_js.language,
    "typescript": ts_ts.language_typescript,
    "tsx": ts_ts.language_tsx,
}

@dataclass
class CodeChunk:
    chunk_id: str
    session_id: str
    file_path: str       # Normalized POSIX relative path (e.g., "backend/main.py")
    language: str        # "python" | "typescript" | "tsx" | "javascript"
    symbol_name: str     # e.g., "WorkoutEngine.analyze" or "handleSubmit"
    symbol_type: str     # "function" | "method" | "class" | "class_header" | "interface" | "type" | "module_top_level" | "file_window"
    parent_name: str | None
    start_line: int      # 1-indexed inclusive
    end_line: int        # 1-indexed inclusive
    line_count: int
    raw_code: str        # Exact source slice for UI highlighting and LLM context
    embed_text: str      # Metadata header + raw_code for Dense + BM25 indexing (Day 3)


def get_language_for_path(rel_path: str) -> str | None:
    return EXTENSION_TO_LANGUAGE.get(Path(rel_path).suffix.lower())


def get_ts_parser(language: str) -> Parser:
    """Cache Tree-sitter parsers per language so we don't reload grammars per file."""
    parser = _PARSER_CACHE.get(language)
    if parser is None:
        factory = _LANGUAGE_FACTORIES.get(language)
        if factory is None:
            raise ValueError(f"Unsupported Tree-sitter language: {language}")
        parser = Parser(Language(factory()))
        _PARSER_CACHE[language] = parser
    return parser


def read_normalized_bytes(file_path: Path) -> bytes | None:
    """Read a source file as UTF-8 bytes with LF line endings; skip binaries."""
    try:
        raw = file_path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    # Normalize Windows CRLF -> LF before parsing so Tree-sitter line numbers match lines[]
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def node_text(node: Node, source_bytes: bytes) -> str:
    """Slice using byte offsets (safe even with UTF-8 emojis or box-drawing chars)."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def node_line_range(node: Node) -> tuple[int, int]:
    """Convert Tree-sitter 0-indexed points to 1-indexed inclusive line numbers."""
    return node.start_point[0] + 1, node.end_point[0] + 1


def _make_chunk_id(
    session_id: str,
    file_path: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
) -> str:
    key = f"{session_id}:{file_path}:{symbol_name}:{start_line}:{end_line}"
    return str(uuid5(NAMESPACE_URL, key))


def _build_embed_text(
    file_path: str,
    language: str,
    symbol_name: str,
    symbol_type: str,
    parent_name: str | None,
    start_line: int,
    end_line: int,
    raw_code: str,
) -> str:
    symbol_label = f"{symbol_type} {symbol_name}"
    if parent_name and not symbol_name.startswith(f"{parent_name}."):
        symbol_label = f"{symbol_label} (in {parent_name})"

    return (
        f"file: {file_path}\n"
        f"language: {language}\n"
        f"symbol: {symbol_label}\n"
        f"lines: {start_line}-{end_line}\n"
        f"---\n"
        f"{raw_code}"
    )


def _emit_chunk(
    chunks: list[CodeChunk],
    session_id: str,
    file_path: str,
    language: str,
    symbol_name: str,
    symbol_type: str,
    parent_name: str | None,
    start_line: int,
    end_line: int,
    lines: list[str],
    covered_lines: set[int] | None = None,
) -> None:
    """Emit a CodeChunk, automatically windowing it if it exceeds MAX_CHUNK_LINES."""
    start_line = max(1, start_line)
    end_line = min(len(lines), end_line)
    if end_line < start_line:
        return

    raw_slice = "\n".join(lines[start_line - 1 : end_line])
    if not raw_slice.strip():
        return

    if covered_lines is not None:
        covered_lines.update(range(start_line, end_line + 1))

    span = end_line - start_line + 1
    if span <= MAX_CHUNK_LINES:
        chunks.append(
            CodeChunk(
                chunk_id=_make_chunk_id(session_id, file_path, symbol_name, start_line, end_line),
                session_id=session_id,
                file_path=file_path,
                language=language,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                parent_name=parent_name,
                start_line=start_line,
                end_line=end_line,
                line_count=span,
                raw_code=raw_slice,
                embed_text=_build_embed_text(
                    file_path, language, symbol_name, symbol_type, parent_name, start_line, end_line, raw_slice
                ),
            )
        )
        return

    # Split oversized symbols into overlapping windows while keeping exact file line numbers
    stride = WINDOW_SIZE_LINES - WINDOW_OVERLAP_LINES
    part = 1
    cur = start_line
    while cur <= end_line:
        win_end = min(end_line, cur + WINDOW_SIZE_LINES - 1)
        win_code = "\n".join(lines[cur - 1 : win_end])
        if win_code.strip():
            part_name = f"{symbol_name} (part {part})"
            chunks.append(
                CodeChunk(
                    chunk_id=_make_chunk_id(session_id, file_path, part_name, cur, win_end),
                    session_id=session_id,
                    file_path=file_path,
                    language=language,
                    symbol_name=part_name,
                    symbol_type=symbol_type,
                    parent_name=parent_name,
                    start_line=cur,
                    end_line=win_end,
                    line_count=win_end - cur + 1,
                    raw_code=win_code,
                    embed_text=_build_embed_text(
                        file_path, language, part_name, symbol_type, parent_name, cur, win_end, win_code
                    ),
                )
            )
            part += 1
        if win_end == end_line:
            break
        cur += stride


def _extract_name(node: Node, source_bytes: bytes, fallback: str = "anonymous") -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return node_text(name_node, source_bytes).strip() or fallback
    return fallback


def _unwrap_python_decorated(node: Node) -> Node | None:
    definition = node.child_by_field_name("definition")
    if definition is not None:
        return definition
    for child in node.children:
        if child.type in ("function_definition", "class_definition"):
            return child
    return None


def _chunk_python(
    root: Node,
    source_bytes: bytes,
    lines: list[str],
    session_id: str,
    file_path: str,
) -> tuple[list[CodeChunk], set[int]]:
    chunks: list[CodeChunk] = []
    covered: set[int] = set()

    for child in root.children:
        outer = child
        inner: Node | None = child

        if child.type == "decorated_definition":
            inner = _unwrap_python_decorated(child)
            if inner is None:
                continue

        if inner.type == "function_definition":
            name = _extract_name(inner, source_bytes)
            s_line, e_line = node_line_range(outer)
            _emit_chunk(chunks, session_id, file_path, "python", name, "function", None, s_line, e_line, lines, covered)

        elif inner.type == "class_definition":
            class_name = _extract_name(inner, source_bytes)
            c_start, c_end = node_line_range(outer)
            c_span = c_end - c_start + 1

            # Compact classes (e.g., Pydantic/SQLModel schemas) stay whole
            if c_span <= CLASS_FULL_CHUNK_MAX_LINES:
                _emit_chunk(chunks, session_id, file_path, "python", class_name, "class", None, c_start, c_end, lines, covered)
                continue

            # Large classes: emit a header chunk + individual method chunks
            body = inner.child_by_field_name("body")
            methods: list[tuple[Node, Node]] = []
            if body is not None:
                for member in body.children:
                    m_outer = member
                    m_inner: Node | None = member
                    if member.type == "decorated_definition":
                        m_inner = _unwrap_python_decorated(member)
                    if m_inner is not None and m_inner.type == "function_definition":
                        methods.append((m_outer, m_inner))

            if not methods:
                # Large data-only class (e.g., huge schema): window the whole class
                _emit_chunk(chunks, session_id, file_path, "python", class_name, "class", None, c_start, c_end, lines, covered)
                continue

            first_method_line = node_line_range(methods[0][0])[0]
            header_end = min(first_method_line - 1, c_start + 35)
            if header_end >= c_start:
                _emit_chunk(
                    chunks, session_id, file_path, "python", f"{class_name} (header)",
                    "class_header", class_name, c_start, header_end, lines, covered,
                )

            for m_outer, m_inner in methods:
                m_name = _extract_name(m_inner, source_bytes)
                m_start, m_end = node_line_range(m_outer)
                _emit_chunk(
                    chunks, session_id, file_path, "python", f"{class_name}.{m_name}",
                    "method", class_name, m_start, m_end, lines, covered,
                )
            covered.update(range(c_start, c_end + 1))

    return chunks, covered


def _chunk_js_ts(
    root: Node,
    source_bytes: bytes,
    lines: list[str],
    session_id: str,
    file_path: str,
    language: str,
) -> tuple[list[CodeChunk], set[int]]:
    chunks: list[CodeChunk] = []
    covered: set[int] = set()

    for child in root.children:
        outer = child
        inner: Node | None = child

        if child.type == "export_statement":
            decl = child.child_by_field_name("declaration")
            if decl is None:
                continue
            inner = decl

        if inner.type in ("function_declaration", "generator_function_declaration"):
            name = _extract_name(inner, source_bytes)
            s_line, e_line = node_line_range(outer)
            _emit_chunk(chunks, session_id, file_path, language, name, "function", None, s_line, e_line, lines, covered)

        elif inner.type == "interface_declaration":
            name = _extract_name(inner, source_bytes)
            s_line, e_line = node_line_range(outer)
            _emit_chunk(chunks, session_id, file_path, language, name, "interface", None, s_line, e_line, lines, covered)

        elif inner.type == "type_alias_declaration":
            name = _extract_name(inner, source_bytes)
            s_line, e_line = node_line_range(outer)
            _emit_chunk(chunks, session_id, file_path, language, name, "type", None, s_line, e_line, lines, covered)

        elif inner.type == "class_declaration":
            class_name = _extract_name(inner, source_bytes)
            c_start, c_end = node_line_range(outer)
            if (c_end - c_start + 1) <= CLASS_FULL_CHUNK_MAX_LINES:
                _emit_chunk(chunks, session_id, file_path, language, class_name, "class", None, c_start, c_end, lines, covered)
                continue

            body = inner.child_by_field_name("body")
            methods = [m for m in body.children if m.type == "method_definition"] if body is not None else []
            if not methods:
                _emit_chunk(chunks, session_id, file_path, language, class_name, "class", None, c_start, c_end, lines, covered)
                continue

            first_method_line = node_line_range(methods[0])[0]
            header_end = min(first_method_line - 1, c_start + 35)
            if header_end >= c_start:
                _emit_chunk(
                    chunks, session_id, file_path, language, f"{class_name} (header)",
                    "class_header", class_name, c_start, header_end, lines, covered,
                )

            for method in methods:
                m_name = _extract_name(method, source_bytes)
                m_start, m_end = node_line_range(method)
                _emit_chunk(
                    chunks, session_id, file_path, language, f"{class_name}.{m_name}",
                    "method", class_name, m_start, m_end, lines, covered,
                )
            covered.update(range(c_start, c_end + 1))

        elif inner.type in ("lexical_declaration", "variable_declaration"):
            declarators = [d for d in inner.children if d.type == "variable_declarator"]
            fn_declarators = []
            for decl in declarators:
                val = decl.child_by_field_name("value")
                if val is not None and val.type in ("arrow_function", "function_expression"):
                    fn_declarators.append(decl)

            for decl in fn_declarators:
                name = _extract_name(decl, source_bytes)
                # Preserve `export const ...` when the declaration holds only this single function
                target_node = outer if len(declarators) == 1 else decl
                s_line, e_line = node_line_range(target_node)
                _emit_chunk(chunks, session_id, file_path, language, name, "function", None, s_line, e_line, lines, covered)

    return chunks, covered


def _emit_leftover_blocks(
    chunks: list[CodeChunk],
    session_id: str,
    file_path: str,
    language: str,
    lines: list[str],
    covered: set[int],
) -> None:
    """Group uncovered top-level lines (imports, FastAPI app setup, constants) into chunks."""
    uncovered_nums = [
        idx + 1
        for idx, line in enumerate(lines)
        if (idx + 1) not in covered and line.strip()
    ]
    if len(uncovered_nums) < MIN_TOP_LEVEL_LINES:
        return

    # Merge nearby uncovered lines separated by <= 2 blank/covered lines
    blocks: list[tuple[int, int]] = []
    b_start = b_end = uncovered_nums[0]
    for ln in uncovered_nums[1:]:
        if ln - b_end <= 3:
            b_end = ln
        else:
            blocks.append((b_start, b_end))
            b_start = b_end = ln
    blocks.append((b_start, b_end))

    block_idx = 1
    for b_start, b_end in blocks:
        non_empty = sum(1 for ln in range(b_start, b_end + 1) if lines[ln - 1].strip())
        if non_empty < MIN_TOP_LEVEL_LINES:
            continue
        symbol_name = "module_top_level" if block_idx == 1 else f"module_top_level_{block_idx}"
        _emit_chunk(
            chunks, session_id, file_path, language, symbol_name,
            "module_top_level", None, b_start, b_end, lines, covered_lines=None,
        )
        block_idx += 1


def chunk_file(local_repo_path: Path, rel_path: str, session_id: str = "local") -> list[CodeChunk]:
    """Parse one source file with Tree-sitter and return semantic CodeChunk objects."""
    language = get_language_for_path(rel_path)
    if language is None:
        return []

    abs_path = local_repo_path / rel_path
    source_bytes = read_normalized_bytes(abs_path)
    if source_bytes is None:
        return []

    text = source_bytes.decode("utf-8", errors="ignore")
    if not text.strip():
        return []

    lines = text.split("\n")
    parser = get_ts_parser(language)
    tree = parser.parse(source_bytes)

    if language == "python":
        chunks, covered = _chunk_python(tree.root_node, source_bytes, lines, session_id, rel_path)
    else:
        chunks, covered = _chunk_js_ts(tree.root_node, source_bytes, lines, session_id, rel_path, language)

    _emit_leftover_blocks(chunks, session_id, rel_path, language, lines, covered)

    # Safety fallback: never drop a non-empty code file (e.g., short config/script)
    if not chunks:
        _emit_chunk(
            chunks, session_id, rel_path, language, Path(rel_path).name,
            "file_window", None, 1, len(lines), lines, covered_lines=None,
        )

    chunks.sort(key=lambda c: (c.start_line, c.end_line))
    return chunks


def chunk_repository(
    local_repo_path: Path,
    source_files: Iterable[str],
    session_id: str = "local",
) -> list[CodeChunk]:
    """Chunk every supported file in a cloned repository."""
    all_chunks: list[CodeChunk] = []
    for rel_path in source_files:
        all_chunks.extend(chunk_file(local_repo_path, rel_path, session_id=session_id))
    return all_chunks