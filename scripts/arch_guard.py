"""AST anti-spaghetti and architecture layer guard used by `check.py`."""

from __future__ import annotations

import ast
from pathlib import Path

MAX_FILE_LINES, WARN_FILE_LINES = 350, 280
MAX_FUNC_LINES, MAX_NESTING = 50, 4
FORBIDDEN_UPSTREAM = frozenset(
    {"live", "ril", "deepseek", "wire", "session", "desk", "desk_wayland", "voice_stt"}
)
LAYER_ORDER = {
    "core": 0,
    "protocol": 0,
    "adapters": 1,
    "engine": 2,
    "session": 2,
    "app": 3,
    "cli": 3,
}
CONTROL_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
)


def _is_swallowed_body(body: list[ast.stmt]) -> bool:
    return all(
        isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        for s in body
    )


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_depth = depth + 1 if isinstance(child, CONTROL_NODES) else depth
        best = max(best, _max_nesting(child, next_depth))
    return best


def _check_func_node(name: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    length = (node.end_lineno or node.lineno) - node.lineno + 1
    nesting = _max_nesting(node)
    errs = (
        [f"{name}:{node.lineno} {node.name}(): {length} lines (max {MAX_FUNC_LINES})"]
        if length > MAX_FUNC_LINES
        else []
    )
    if nesting > MAX_NESTING:
        errs.append(f"{name}:{node.lineno} {node.name}(): nesting {nesting} (max {MAX_NESTING})")
    return errs


def _check_except_node(name: str, node: ast.ExceptHandler) -> list[str]:
    if node.type is None:
        return [f"{name}:{node.lineno} bare except: forbidden"]
    if (
        isinstance(node.type, ast.Name)
        and node.type.id in ("Exception", "BaseException")
        and _is_swallowed_body(node.body)
    ):
        return [f"{name}:{node.lineno} silent except {node.type.id}: forbidden"]
    return []


def _check_file(root: Path, path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    source = path.read_text(encoding="utf-8")
    lines, name = len(source.splitlines()), path.relative_to(root).as_posix()
    if lines > MAX_FILE_LINES:
        errors.append(f"{name}: {lines} lines (max {MAX_FILE_LINES})")
    elif lines > WARN_FILE_LINES:
        warnings.append(f"{name}: {lines} lines (warn > {WARN_FILE_LINES})")
    for node in ast.walk(ast.parse(source, filename=name)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            errors.extend(_check_func_node(name, node))
        elif isinstance(node, ast.ExceptHandler):
            errors.extend(_check_except_node(name, node))
    return errors, warnings


def _record_import(
    rel_name: str,
    mod: str,
    target: str,
    lineno: int,
    deps: set[str],
    errors: list[str],
) -> None:
    top = target.split(".", 1)[0]
    if top in FORBIDDEN_UPSTREAM:
        errors.append(f"{rel_name}:{lineno} forbidden upstream import: {target}")
        return
    src_layer, dst_layer = LAYER_ORDER.get(mod.split(".", 1)[0]), LAYER_ORDER.get(top)
    if src_layer is not None and dst_layer is not None and src_layer < dst_layer:
        errors.append(f"{rel_name}:{lineno} layer violation: {mod} -> {target}")
    if dst_layer is not None or top == mod.split(".", 1)[0]:
        deps.add(target)


def _collect_src_imports(root: Path, src_root: Path) -> tuple[dict[str, set[str]], list[str]]:
    graph: dict[str, set[str]] = {}
    errors: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        mod = ".".join(path.relative_to(src_root).with_suffix("").parts).removesuffix(".__init__")
        rel_name = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel_name)
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _record_import(rel_name, mod, alias.name, node.lineno, deps, errors)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                _record_import(rel_name, mod, node.module, node.lineno, deps, errors)
        graph[mod] = deps
    return graph, errors


def _find_cycles(graph: dict[str, set[str]]) -> list[str]:
    state: dict[str, int] = {}
    cycles: list[str] = []
    stack: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt in graph and state.get(nxt, 0) == 1:
                cycles.append(" -> ".join([*stack[stack.index(nxt) :], nxt]))
            elif nxt in graph and state.get(nxt, 0) == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for mod in sorted(graph):
        if state.get(mod, 0) == 0:
            dfs(mod)
    return cycles


def check_repo(root: Path, py_files: list[Path]) -> tuple[list[str], list[str]]:
    """Return `(errors, warnings)` for AST anti-spaghetti rules and `src/` layer boundaries."""
    errors: list[str] = []
    warnings: list[str] = []
    for path in py_files:
        file_errs, file_warns = _check_file(root, path)
        errors.extend(file_errs)
        warnings.extend(file_warns)
    src_root = root / "src"
    if src_root.is_dir():
        graph, arch_errors = _collect_src_imports(root, src_root)
        errors.extend(arch_errors)
        errors.extend(f"circular import: {cycle}" for cycle in _find_cycles(graph))
    return errors, warnings
