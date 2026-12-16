"""Human-readable IR formatter for debugging and inspection."""

from __future__ import annotations

from ir.nodes import (
    AssignStmt,
    AugAssignStmt,
    BinOp,
    BoolLit,
    BreakStmt,
    BuiltinExpr,
    CallExpr,
    ContinueStmt,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    FloatLit,
    ForEachStmt,
    ForRangeStmt,
    FuncDef,
    IfStmt,
    IndexAccess,
    IndexLValue,
    IntLit,
    ListLit,
    LValue,
    MapLit,
    ParamMode,
    PrintStmt,
    Program,
    ReturnStmt,
    Stmt,
    StrLit,
    StructLit,
    UnaryOp,
    VarDecl,
    VarExpr,
    VarLValue,
    WhileStmt,
)


def format_program(prog: Program) -> str:
    lines: list[str] = []
    for s in prog.structs:
        lines.append(f"struct {s.name} {{")
        for f in s.fields:
            lines.append(f"  {f.name}: {f.ty}")
        lines.append("}")
        lines.append("")
    for fn in prog.functions:
        params = ", ".join(
            f"{'inout ' if p.mode == ParamMode.INOUT else ''}{p.name}: {p.ty}" for p in fn.params
        )
        lines.append(f"fn {fn.name}({params}) -> {fn.return_type} {{")
        lines.extend(_fmt_stmts(fn.body, 1))
        lines.append("}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _fmt_stmts(stmts: list[Stmt], indent: int) -> list[str]:
    pad = "  " * indent
    out: list[str] = []
    for st in stmts:
        if isinstance(st, VarDecl):
            ty = f": {st.ty}" if st.ty else ""
            out.append(f"{pad}let {st.name}{ty} = {_fmt_expr(st.init)}")
        elif isinstance(st, AssignStmt):
            out.append(f"{pad}{_fmt_lv(st.target)} = {_fmt_expr(st.value)}")
        elif isinstance(st, AugAssignStmt):
            out.append(f"{pad}{_fmt_lv(st.target)} {st.op.value}= {_fmt_expr(st.value)}")
        elif isinstance(st, IfStmt):
            out.append(f"{pad}if {_fmt_expr(st.cond)} {{")
            out.extend(_fmt_stmts(st.then_body, indent + 1))
            if st.else_body:
                out.append(f"{pad}}} else {{")
                out.extend(_fmt_stmts(st.else_body, indent + 1))
            out.append(f"{pad}}}")
        elif isinstance(st, WhileStmt):
            out.append(f"{pad}while {_fmt_expr(st.cond)} {{")
            out.extend(_fmt_stmts(st.body, indent + 1))
            out.append(f"{pad}}}")
        elif isinstance(st, ForRangeStmt):
            dots = "..=" if st.inclusive else ".."
            step = f" step {_fmt_expr(st.step)}" if st.step else ""
            out.append(f"{pad}for {st.var} in {_fmt_expr(st.start)}{dots}{_fmt_expr(st.end)}{step} {{")
            out.extend(_fmt_stmts(st.body, indent + 1))
            out.append(f"{pad}}}")
        elif isinstance(st, ForEachStmt):
            lhs = f"({st.key_var}, {st.var})" if st.key_var else st.var
            out.append(f"{pad}for {lhs} in {_fmt_expr(st.iterable)} {{")
            out.extend(_fmt_stmts(st.body, indent + 1))
            out.append(f"{pad}}}")
        elif isinstance(st, BreakStmt):
            out.append(f"{pad}break")
        elif isinstance(st, ContinueStmt):
            out.append(f"{pad}continue")
        elif isinstance(st, ReturnStmt):
            out.append(f"{pad}return" + (f" {_fmt_expr(st.value)}" if st.value else ""))
        elif isinstance(st, PrintStmt):
            args = ", ".join(_fmt_expr(a) for a in st.args)
            out.append(f"{pad}print({args})")
        elif isinstance(st, ExprStmt):
            out.append(f"{pad}{_fmt_expr(st.expr)}")
    return out


def _fmt_lv(lv: LValue) -> str:
    if isinstance(lv, VarLValue):
        return lv.name
    if isinstance(lv, FieldLValue):
        return f"{_fmt_lv(lv.target)}.{lv.field_name}"
    if isinstance(lv, IndexLValue):
        return f"{_fmt_lv(lv.target)}[{_fmt_expr(lv.index)}]"
    return "?"


def _fmt_expr(e: Expr) -> str:
    if isinstance(e, IntLit):
        return str(e.value)
    if isinstance(e, FloatLit):
        return repr(e.value)
    if isinstance(e, BoolLit):
        return "true" if e.value else "false"
    if isinstance(e, StrLit):
        return repr(e.value)
    if isinstance(e, VarExpr):
        return e.name
    if isinstance(e, ListLit):
        return "[" + ", ".join(_fmt_expr(x) for x in e.elems) + "]"
    if isinstance(e, MapLit):
        return "{" + ", ".join(f"{_fmt_expr(k)}: {_fmt_expr(v)}" for k, v in e.entries) + "}"
    if isinstance(e, StructLit):
        return f"{e.struct_name} {{ " + ", ".join(f"{k}: {_fmt_expr(v)}" for k, v in e.fields) + " }"
    if isinstance(e, FieldAccess):
        return f"{_fmt_expr(e.obj)}.{e.field_name}"
    if isinstance(e, IndexAccess):
        return f"{_fmt_expr(e.obj)}[{_fmt_expr(e.index)}]"
    if isinstance(e, UnaryOp):
        return f"({e.op.value}{_fmt_expr(e.operand)})"
    if isinstance(e, BinOp):
        return f"({_fmt_expr(e.left)} {e.op.value} {_fmt_expr(e.right)})"
    if isinstance(e, CallExpr):
        return f"{e.func}(" + ", ".join(_fmt_expr(a) for a in e.args) + ")"
    if isinstance(e, BuiltinExpr):
        return f"@{e.op.value}(" + ", ".join(_fmt_expr(a) for a in e.args) + ")"
    return "?"
