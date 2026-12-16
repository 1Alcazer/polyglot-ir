"""Shared utilities for code generation backends."""

from __future__ import annotations

import json

from ir.nodes import (
    AssignStmt,
    AugAssignStmt,
    BinOp,
    BoolLit,
    BreakStmt,
    BuiltinExpr,
    BuiltinKind,
    CallExpr,
    ContinueStmt,
    Expr,
    ExprStmt,
    FieldAccess,
    FloatLit,
    ForEachStmt,
    ForRangeStmt,
    FuncDef,
    IfStmt,
    IndexAccess,
    IntLit,
    IRType,
    ListLit,
    ListType,
    MapLit,
    MapType,
    PrintStmt,
    ReturnStmt,
    Stmt,
    StrLit,
    StructLit,
    StructType,
    UnaryOp,
    VarDecl,
    VarExpr,
    VarLValue,
    WhileStmt,
    lvalue_root_name,
)


PYTHON_KEYWORDS = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "match", "case", "type", "print", "len", "abs", "min", "max", "int", "float",
    "str", "bool", "list", "dict", "sorted",
})

JS_KEYWORDS = frozenset({
    "break", "case", "catch", "class", "const", "continue", "debugger", "default",
    "delete", "do", "else", "enum", "export", "extends", "false", "finally",
    "for", "function", "if", "implements", "import", "in", "instanceof",
    "interface", "let", "new", "null", "package", "private", "protected",
    "public", "return", "static", "super", "switch", "this", "throw", "true",
    "try", "typeof", "var", "void", "while", "with", "yield", "await", "async",
    "of", "Math", "Map", "Set", "Array", "Object", "String", "Number", "Boolean",
    "JSON", "console",
})

RUST_KEYWORDS = frozenset({
    "as", "break", "const", "continue", "crate", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod",
    "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct",
    "super", "trait", "true", "type", "unsafe", "use", "where", "while",
    "async", "await", "dyn", "abstract", "become", "box", "do", "final",
    "macro", "override", "priv", "typeof", "unsized", "virtual", "yield", "try",
    "String", "Vec", "BTreeMap", "Option", "Result", "Some", "None", "Ok", "Err",
})

C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if", "inline",
    "int", "long", "register", "restrict", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "typedef", "union", "unsigned", "void",
    "volatile", "while", "_Bool", "_Complex", "_Imaginary", "bool", "true",
    "false", "NULL", "printf", "snprintf", "malloc", "calloc", "realloc", "free",
    "strlen", "strcmp", "memcpy", "memmove",
})

CPP_KEYWORDS = C_KEYWORDS | frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "bitand", "bitor", "catch",
    "class", "compl", "concept", "consteval", "constexpr", "constinit",
    "const_cast", "co_await", "co_return", "co_yield", "decltype", "delete",
    "dynamic_cast", "explicit", "export", "friend", "mutable", "namespace",
    "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq",
    "private", "protected", "public", "reinterpret_cast", "requires",
    "static_assert", "static_cast", "template", "this", "thread_local",
    "throw", "try", "typeid", "typename", "using", "virtual", "wchar_t",
    "xor", "xor_eq", "std", "string", "vector", "map",
})


def safe_ident(name: str, keywords: frozenset[str], prefix: str = "pg_") -> str:
    """Escape identifier only if it collides with target keywords."""
    if name in keywords:
        return f"{prefix}{name}"
    if name.startswith("__pg_"):
        return f"pg_{name.lstrip('_')}"
    return name


def escape_string_literal(s: str, style: str = "c") -> str:
    """Escape a Python string into a quoted string literal for target languages."""
    if style == "rust":
        out = ['"']
        for ch in s:
            if ch == '"':
                out.append('\\"')
            elif ch == "\\":
                out.append("\\\\")
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 0x20 or ord(ch) == 0x7F:
                out.append(f"\\u{{{ord(ch):x}}}")
            else:
                out.append(ch)
        out.append('"')
        return "".join(out)
    # C / C++ / JS / Python
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def format_float_literal(val: float) -> str:
    """Format a float literal cleanly so all 5 compilers parse it as f64/double."""
    if val == 0.0:
        return "0.0"
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def collect_mutated_locals(stmts: list[Stmt]) -> set[str]:
    """Collect local/param variable names that are mutated or reassigned in stmts."""
    mutated: set[str] = set()
    for st in stmts:
        if isinstance(st, (AssignStmt, AugAssignStmt)):
            mutated.add(lvalue_root_name(st.target))
            _collect_mut_expr(st.value, mutated)
        elif isinstance(st, VarDecl):
            _collect_mut_expr(st.init, mutated)
        elif isinstance(st, IfStmt):
            mutated.update(collect_mutated_locals(st.then_body))
            mutated.update(collect_mutated_locals(st.else_body))
        elif isinstance(st, (WhileStmt, ForRangeStmt, ForEachStmt)):
            mutated.update(collect_mutated_locals(st.body))
        elif isinstance(st, ReturnStmt) and st.value is not None:
            _collect_mut_expr(st.value, mutated)
        elif isinstance(st, ExprStmt):
            _collect_mut_expr(st.expr, mutated)
        elif isinstance(st, PrintStmt):
            for a in st.args:
                _collect_mut_expr(a, mutated)
    return mutated


def collect_reassigned_vars(stmts: list[Stmt]) -> set[str]:
    """Collect variables reassigned as a whole (VarLValue) in stmts."""
    reassigned: set[str] = set()
    for st in stmts:
        if isinstance(st, (AssignStmt, AugAssignStmt)) and isinstance(st.target, VarLValue):
            reassigned.add(st.target.name)
        elif isinstance(st, IfStmt):
            reassigned.update(collect_reassigned_vars(st.then_body))
            reassigned.update(collect_reassigned_vars(st.else_body))
        elif isinstance(st, (WhileStmt, ForRangeStmt, ForEachStmt)):
            reassigned.update(collect_reassigned_vars(st.body))
    return reassigned


def _collect_mut_expr(expr: Expr, out: set[str]) -> None:
    if isinstance(expr, BuiltinExpr):
        if expr.op in (BuiltinKind.LIST_PUSH, BuiltinKind.LIST_POP, BuiltinKind.MAP_REMOVE):
            if expr.args and isinstance(expr.args[0], VarExpr):
                out.add(expr.args[0].name)
        for a in expr.args:
            _collect_mut_expr(a, out)
    elif isinstance(expr, CallExpr):
        for a in expr.args:
            if isinstance(a, VarExpr):
                # Conservative: handled by caller if param is INOUT, or check fn signature in backend
                pass
            _collect_mut_expr(a, out)
    elif isinstance(expr, ListLit):
        for e in expr.elems:
            _collect_mut_expr(e, out)
    elif isinstance(expr, MapLit):
        for k, v in expr.entries:
            _collect_mut_expr(k, out)
            _collect_mut_expr(v, out)
    elif isinstance(expr, StructLit):
        for _, v in expr.fields:
            _collect_mut_expr(v, out)
    elif isinstance(expr, FieldAccess):
        _collect_mut_expr(expr.obj, out)
    elif isinstance(expr, IndexAccess):
        _collect_mut_expr(expr.obj, out)
        _collect_mut_expr(expr.index, out)
    elif isinstance(expr, UnaryOp):
        _collect_mut_expr(expr.operand, out)
    elif isinstance(expr, BinOp):
        _collect_mut_expr(expr.left, out)
        _collect_mut_expr(expr.right, out)


def collect_used_builtins(prog_funcs: list[FuncDef]) -> set[BuiltinKind]:
    used: set[BuiltinKind] = set()

    def visit_stmts(stmts: list[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                visit_expr(st.init)
            elif isinstance(st, (AssignStmt, AugAssignStmt)):
                visit_lv(st.target)
                visit_expr(st.value)
            elif isinstance(st, IfStmt):
                visit_expr(st.cond)
                visit_stmts(st.then_body)
                visit_stmts(st.else_body)
            elif isinstance(st, WhileStmt):
                visit_expr(st.cond)
                visit_stmts(st.body)
            elif isinstance(st, ForRangeStmt):
                visit_expr(st.start)
                visit_expr(st.end)
                if st.step:
                    visit_expr(st.step)
                visit_stmts(st.body)
            elif isinstance(st, ForEachStmt):
                visit_expr(st.iterable)
                visit_stmts(st.body)
            elif isinstance(st, ReturnStmt) and st.value:
                visit_expr(st.value)
            elif isinstance(st, ExprStmt):
                visit_expr(st.expr)
            elif isinstance(st, PrintStmt):
                for a in st.args:
                    visit_expr(a)

    def visit_lv(lv) -> None:
        if hasattr(lv, "target"):
            visit_lv(lv.target)
        if hasattr(lv, "index"):
            visit_expr(lv.index)

    def visit_expr(e: Expr) -> None:
        if isinstance(e, BuiltinExpr):
            used.add(e.op)
            for a in e.args:
                visit_expr(a)
        elif isinstance(e, ListLit):
            for x in e.elems:
                visit_expr(x)
        elif isinstance(e, MapLit):
            for k, v in e.entries:
                visit_expr(k)
                visit_expr(v)
        elif isinstance(e, StructLit):
            for _, v in e.fields:
                visit_expr(v)
        elif isinstance(e, FieldAccess):
            visit_expr(e.obj)
        elif isinstance(e, IndexAccess):
            visit_expr(e.obj)
            visit_expr(e.index)
        elif isinstance(e, UnaryOp):
            visit_expr(e.operand)
        elif isinstance(e, BinOp):
            visit_expr(e.left)
            visit_expr(e.right)
        elif isinstance(e, CallExpr):
            for a in e.args:
                visit_expr(a)

    for fn in prog_funcs:
        visit_stmts(fn.body)
    return used


def collect_used_binops(prog_funcs: list[FuncDef]) -> set:
    from ir.nodes import BinOpKind

    ops: set[BinOpKind] = set()

    def vs(stmts: list[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                ve(st.init)
            elif isinstance(st, (AssignStmt, AugAssignStmt)):
                if isinstance(st, AugAssignStmt):
                    ops.add(st.op)
                ve(st.value)
            elif isinstance(st, IfStmt):
                ve(st.cond)
                vs(st.then_body)
                vs(st.else_body)
            elif isinstance(st, WhileStmt):
                ve(st.cond)
                vs(st.body)
            elif isinstance(st, ForRangeStmt):
                ve(st.start)
                ve(st.end)
                if st.step:
                    ve(st.step)
                vs(st.body)
            elif isinstance(st, ForEachStmt):
                ve(st.iterable)
                vs(st.body)
            elif isinstance(st, ReturnStmt) and st.value:
                ve(st.value)
            elif isinstance(st, ExprStmt):
                ve(st.expr)
            elif isinstance(st, PrintStmt):
                for a in st.args:
                    ve(a)

    def ve(e: Expr) -> None:
        if isinstance(e, BinOp):
            ops.add(e.op)
            ve(e.left)
            ve(e.right)
        elif isinstance(e, UnaryOp):
            ve(e.operand)
        elif isinstance(e, ListLit):
            for x in e.elems:
                ve(x)
        elif isinstance(e, MapLit):
            for k, v in e.entries:
                ve(k)
                ve(v)
        elif isinstance(e, StructLit):
            for _, v in e.fields:
                ve(v)
        elif isinstance(e, FieldAccess):
            ve(e.obj)
        elif isinstance(e, IndexAccess):
            ve(e.obj)
            ve(e.index)
        elif isinstance(e, (CallExpr, BuiltinExpr)):
            for a in e.args:
                ve(a)

    for fn in prog_funcs:
        vs(fn.body)
    return ops


def collect_all_types(prog_structs, prog_funcs) -> list[IRType]:
    """Collect all distinct IRTypes appearing in the program (topologically ordered)."""
    seen: list[IRType] = []

    def add_ty(ty: IRType | None) -> None:
        if ty is None or ty in seen:
            return
        if isinstance(ty, ListType):
            add_ty(ty.elem)
        elif isinstance(ty, MapType):
            add_ty(ty.key)
            add_ty(ty.val)
        if ty not in seen:
            seen.append(ty)

    for s in prog_structs:
        for f in s.fields:
            add_ty(f.ty)
        add_ty(StructType(s.name))

    def vs(stmts: list[Stmt]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                add_ty(st.ty)
                ve(st.init)
            elif isinstance(st, (AssignStmt, AugAssignStmt)):
                ve(st.value)
            elif isinstance(st, IfStmt):
                ve(st.cond)
                vs(st.then_body)
                vs(st.else_body)
            elif isinstance(st, WhileStmt):
                ve(st.cond)
                vs(st.body)
            elif isinstance(st, ForRangeStmt):
                ve(st.start)
                ve(st.end)
                if st.step:
                    ve(st.step)
                vs(st.body)
            elif isinstance(st, ForEachStmt):
                ve(st.iterable)
                vs(st.body)
            elif isinstance(st, ReturnStmt) and st.value:
                ve(st.value)
            elif isinstance(st, ExprStmt):
                ve(st.expr)
            elif isinstance(st, PrintStmt):
                for a in st.args:
                    ve(a)

    def ve(e: Expr) -> None:
        add_ty(e.ty)
        if isinstance(e, ListLit):
            for x in e.elems:
                ve(x)
        elif isinstance(e, MapLit):
            for k, v in e.entries:
                ve(k)
                ve(v)
        elif isinstance(e, StructLit):
            for _, v in e.fields:
                ve(v)
        elif isinstance(e, FieldAccess):
            ve(e.obj)
        elif isinstance(e, IndexAccess):
            ve(e.obj)
            ve(e.index)
        elif isinstance(e, UnaryOp):
            ve(e.operand)
        elif isinstance(e, BinOp):
            ve(e.left)
            ve(e.right)
        elif isinstance(e, (CallExpr, BuiltinExpr)):
            for a in e.args:
                ve(a)

    for fn in prog_funcs:
        for p in fn.params:
            add_ty(p.ty)
        add_ty(fn.return_type)
        vs(fn.body)
    return seen
