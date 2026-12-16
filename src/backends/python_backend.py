"""Python 3 code generation backend."""

from __future__ import annotations

from backends.common import (
    PYTHON_KEYWORDS,
    collect_used_binops,
    collect_used_builtins,
    escape_string_literal,
    format_float_literal,
    safe_ident,
)
from ir.nodes import (
    AssignStmt,
    AugAssignStmt,
    BinOp,
    BinOpKind,
    BoolLit,
    BreakStmt,
    BuiltinExpr,
    BuiltinKind,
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
    IRType,
    ListLit,
    ListType,
    LValue,
    MapLit,
    MapType,
    PrimKind,
    PrimType,
    PrintStmt,
    Program,
    ReturnStmt,
    Stmt,
    StrLit,
    StructDef,
    StructLit,
    StructType,
    UnaryOp,
    UnaryOpKind,
    VarDecl,
    VarExpr,
    VarLValue,
    WhileStmt,
)


def _py_id(name: str) -> str:
    return safe_ident(name, PYTHON_KEYWORDS)


def _py_type(ty: IRType) -> str:
    if isinstance(ty, PrimType):
        return {
            PrimKind.INT: "int",
            PrimKind.FLOAT: "float",
            PrimKind.BOOL: "bool",
            PrimKind.STR: "str",
            PrimKind.VOID: "None",
        }[ty.kind]
    if isinstance(ty, ListType):
        return f"list[{_py_type(ty.elem)}]"
    if isinstance(ty, MapType):
        return f"dict[{_py_type(ty.key)}, {_py_type(ty.val)}]"
    if isinstance(ty, StructType):
        return _py_id(ty.name)
    raise AssertionError(f"Unknown type: {ty}")


class PythonBackend:
    """Emits clean, strongly-typed Python 3 code from a checked IR Program."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.used_builtins = collect_used_builtins(program.functions)
        self.used_binops = collect_used_binops(program.functions)
        self.needs_print = self._has_print()
        self.needs_deepcopy = self._uses_compound_types()

    def _has_print(self) -> bool:
        def has_p(stmts: list[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, PrintStmt):
                    return True
                if isinstance(s, IfStmt) and (has_p(s.then_body) or has_p(s.else_body)):
                    return True
                if isinstance(s, (WhileStmt, ForRangeStmt, ForEachStmt)) and has_p(s.body):
                    return True
            return False

        return any(has_p(f.body) for f in self.program.functions)

    def _uses_compound_types(self) -> bool:
        if self.program.structs:
            return True
        for f in self.program.functions:
            for p in f.params:
                if p.ty.is_compound():
                    return True
            if f.return_type.is_compound():
                return True
        return self._stmts_have_compound()

    def _stmts_have_compound(self) -> bool:
        def scan(stmts: list[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, VarDecl) and s.ty and s.ty.is_compound():
                    return True
                if isinstance(s, IfStmt) and (scan(s.then_body) or scan(s.else_body)):
                    return True
                if isinstance(s, (WhileStmt, ForRangeStmt, ForEachStmt)) and scan(s.body):
                    return True
            return False

        return any(scan(f.body) for f in self.program.functions)

    def emit(self) -> str:
        lines: list[str] = ["from __future__ import annotations", ""]
        if self.needs_deepcopy or self.needs_print:
            lines.append("import copy")
        if BuiltinKind.SQRT in self.used_builtins or BuiltinKind.FLOOR in self.used_builtins or BuiltinKind.CEIL in self.used_builtins:
            lines.append("import math")
        if self.program.structs:
            lines.append("from dataclasses import dataclass, fields, is_dataclass")
        elif self.needs_print:
            lines.append("from dataclasses import fields, is_dataclass")
        lines.append("")

        # Helpers
        if BinOpKind.IDIV in self.used_binops or BinOpKind.MOD in self.used_binops:
            lines.extend([
                "def _pg_idiv(a: int, b: int) -> int:",
                "    q = abs(a) // abs(b)",
                "    return -q if (a < 0) ^ (b < 0) else q",
                "",
            ])
        if BinOpKind.MOD in self.used_binops:
            lines.extend([
                "def _pg_mod(a: int, b: int) -> int:",
                "    return a - _pg_idiv(a, b) * b",
                "",
            ])
        if BuiltinKind.TO_INT in self.used_builtins:
            lines.extend([
                "def _pg_to_int(x: object) -> int:",
                "    if isinstance(x, bool):",
                "        return 1 if x else 0",
                "    return int(x)  # type: ignore[arg-type]",
                "",
            ])
        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            lines.extend([
                "def _pg_fmt(v: object) -> str:",
                "    if isinstance(v, bool):",
                '        return "true" if v else "false"',
                "    if isinstance(v, float):",
                "        z = 0.0 if v == 0.0 else v",
                '        return f"{z:.12g}"',
                "    if isinstance(v, str):",
                "        return v",
                "    if isinstance(v, list):",
                '        return "[" + ", ".join(_pg_fmt(x) for x in v) + "]"',
                "    if isinstance(v, dict):",
                '        return "{" + ", ".join(f"{_pg_fmt(k)}: {_pg_fmt(v[k])}" for k in sorted(v.keys())) + "}"',
                "    if is_dataclass(v):",
                '        parts = ", ".join(f"{f.name}: {_pg_fmt(getattr(v, f.name))}" for f in fields(v))',
                '        return f"{type(v).__name__} {{ {parts} }}"',
                "    return str(v)",
                "",
            ])

        for s in self.program.structs:
            lines.extend(self._emit_struct(s))
            lines.append("")

        for fn in self.program.functions:
            lines.extend(self._emit_func(fn))
            lines.append("")

        lines.extend([
            'if __name__ == "__main__":',
            "    main()",
            "",
        ])
        return "\n".join(lines)

    def _emit_struct(self, s: StructDef) -> list[str]:
        out = ["@dataclass", f"class {_py_id(s.name)}:"]
        if not s.fields:
            out.append("    pass")
        else:
            for f in s.fields:
                out.append(f"    {_py_id(f.name)}: {_py_type(f.ty)}")
        return out

    def _emit_func(self, fn: FuncDef) -> list[str]:
        params = ", ".join(f"{_py_id(p.name)}: {_py_type(p.ty)}" for p in fn.params)
        ret = _py_type(fn.return_type)
        out = [f"def {_py_id(fn.name)}({params}) -> {ret}:"]
        if not fn.body:
            out.append("    pass")
        else:
            out.extend(self._emit_stmts(fn.body, 1))
        return out

    def _emit_stmts(self, stmts: list[Stmt], indent: int) -> list[str]:
        pad = "    " * indent
        out: list[str] = []
        for st in stmts:
            if isinstance(st, VarDecl):
                rhs = self._emit_owned_expr(st.init)
                ty_ann = f": {_py_type(st.ty)}" if st.ty else ""
                out.append(f"{pad}{_py_id(st.name)}{ty_ann} = {rhs}")
            elif isinstance(st, AssignStmt):
                out.append(f"{pad}{self._emit_lv(st.target)} = {self._emit_owned_expr(st.value)}")
            elif isinstance(st, AugAssignStmt):
                lv = self._emit_lv(st.target)
                rhs = self._emit_expr(st.value)
                if st.op == BinOpKind.IDIV:
                    out.append(f"{pad}{lv} = _pg_idiv({lv}, {rhs})")
                elif st.op == BinOpKind.MOD:
                    out.append(f"{pad}{lv} = _pg_mod({lv}, {rhs})")
                else:
                    out.append(f"{pad}{lv} {st.op.value}= {rhs}")
            elif isinstance(st, IfStmt):
                out.append(f"{pad}if {self._emit_expr(st.cond)}:")
                out.extend(self._emit_stmts(st.then_body, indent + 1) or [f"{pad}    pass"])
                else_body = st.else_body
                while len(else_body) == 1 and isinstance(else_body[0], IfStmt):
                    elif_st = else_body[0]
                    out.append(f"{pad}elif {self._emit_expr(elif_st.cond)}:")
                    out.extend(self._emit_stmts(elif_st.then_body, indent + 1) or [f"{pad}    pass"])
                    else_body = elif_st.else_body
                if else_body:
                    out.append(f"{pad}else:")
                    out.extend(self._emit_stmts(else_body, indent + 1) or [f"{pad}    pass"])
            elif isinstance(st, WhileStmt):
                out.append(f"{pad}while {self._emit_expr(st.cond)}:")
                out.extend(self._emit_stmts(st.body, indent + 1) or [f"{pad}    pass"])
            elif isinstance(st, ForRangeStmt):
                s = self._emit_expr(st.start)
                e = self._emit_expr(st.end)
                if st.step is None:
                    stop = f"({e}) + 1" if st.inclusive else e
                    args = f"{s}, {stop}"
                else:
                    step_s = self._emit_expr(st.step)
                    if st.inclusive:
                        if isinstance(st.step, IntLit):
                            stop = f"({e}) + 1" if st.step.value >= 0 else f"({e}) - 1"
                            args = f"{s}, {stop}, {step_s}"
                        else:
                            args = f"{s}, (({e}) + 1 if (__pg_st := {step_s}) >= 0 else ({e}) - 1), __pg_st"
                    else:
                        args = f"{s}, {e}, {step_s}"
                out.append(f"{pad}for {_py_id(st.var)} in range({args}):")
                out.extend(self._emit_stmts(st.body, indent + 1) or [f"{pad}    pass"])
            elif isinstance(st, ForEachStmt):
                it_expr = self._emit_expr(st.iterable)
                if isinstance(st.iterable.ty, MapType):
                    if st.key_var is not None:
                        k_name = _py_id(st.key_var)
                        v_name = _py_id(st.var)
                        out.append(f"{pad}for {k_name} in sorted({it_expr}.keys()):")
                        out.append(f"{pad}    {v_name} = {it_expr}[{k_name}]")
                        out.extend(self._emit_stmts(st.body, indent + 1))
                    else:
                        out.append(f"{pad}for {_py_id(st.var)} in sorted({it_expr}.keys()):")
                        out.extend(self._emit_stmts(st.body, indent + 1) or [f"{pad}    pass"])
                else:
                    out.append(f"{pad}for {_py_id(st.var)} in {it_expr}:")
                    out.extend(self._emit_stmts(st.body, indent + 1) or [f"{pad}    pass"])
            elif isinstance(st, BreakStmt):
                out.append(f"{pad}break")
            elif isinstance(st, ContinueStmt):
                out.append(f"{pad}continue")
            elif isinstance(st, ReturnStmt):
                if st.value is None:
                    out.append(f"{pad}return")
                else:
                    out.append(f"{pad}return {self._emit_owned_expr(st.value)}")
            elif isinstance(st, ExprStmt):
                out.append(f"{pad}{self._emit_expr(st.expr)}")
            elif isinstance(st, PrintStmt):
                if not st.args:
                    out.append(f"{pad}print()")
                else:
                    parts = ", ".join(f"_pg_fmt({self._emit_expr(a)})" for a in st.args)
                    out.append(f"{pad}print({parts})")
        return out

    def _emit_lv(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            return _py_id(lv.name)
        if isinstance(lv, FieldLValue):
            return f"{self._emit_lv(lv.target)}.{_py_id(lv.field_name)}"
        if isinstance(lv, IndexLValue):
            return f"{self._emit_lv(lv.target)}[{self._emit_expr(lv.index)}]"
        raise AssertionError(f"Unknown LValue: {lv}")

    def _emit_owned_expr(self, expr: Expr) -> str:
        raw = self._emit_expr(expr)
        if (
            expr.ty is not None
            and expr.ty.is_compound()
            and isinstance(expr, (VarExpr, FieldAccess, IndexAccess))
        ):
            return f"copy.deepcopy({raw})"
        return raw

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            return str(expr.value)
        if isinstance(expr, FloatLit):
            return format_float_literal(expr.value)
        if isinstance(expr, BoolLit):
            return "True" if expr.value else "False"
        if isinstance(expr, StrLit):
            return escape_string_literal(expr.value, style="py")
        if isinstance(expr, VarExpr):
            return _py_id(expr.name)
        if isinstance(expr, ListLit):
            elems = ", ".join(self._emit_owned_expr(e) for e in expr.elems)
            return f"[{elems}]"
        if isinstance(expr, MapLit):
            entries = ", ".join(
                f"{self._emit_expr(k)}: {self._emit_owned_expr(v)}" for k, v in expr.entries
            )
            return f"{{{entries}}}"
        if isinstance(expr, StructLit):
            fields = ", ".join(
                f"{_py_id(k)}={self._emit_owned_expr(v)}" for k, v in expr.fields
            )
            return f"{_py_id(expr.struct_name)}({fields})"
        if isinstance(expr, FieldAccess):
            return f"{self._emit_expr(expr.obj)}.{_py_id(expr.field_name)}"
        if isinstance(expr, IndexAccess):
            return f"{self._emit_expr(expr.obj)}[{self._emit_expr(expr.index)}]"
        if isinstance(expr, UnaryOp):
            if expr.op == UnaryOpKind.NOT:
                return f"(not {self._emit_expr(expr.operand)})"
            return f"(-{self._emit_expr(expr.operand)})"
        if isinstance(expr, BinOp):
            l = self._emit_expr(expr.left)
            r = self._emit_expr(expr.right)
            if expr.op == BinOpKind.IDIV:
                return f"_pg_idiv({l}, {r})"
            if expr.op == BinOpKind.MOD:
                return f"_pg_mod({l}, {r})"
            if expr.op == BinOpKind.FLOOR_DIV:
                return f"({l} // {r})"
            if expr.op == BinOpKind.FDIV:
                return f"({l} / {r})"
            if expr.op == BinOpKind.AND:
                return f"({l} and {r})"
            if expr.op == BinOpKind.OR:
                return f"({l} or {r})"
            return f"({l} {expr.op.value} {r})"
        if isinstance(expr, CallExpr):
            args = ", ".join(self._emit_expr(a) for a in expr.args)
            return f"{_py_id(expr.func)}({args})"
        if isinstance(expr, BuiltinExpr):
            return self._emit_builtin(expr)
        raise AssertionError(f"Unknown expr: {expr}")

    def _emit_builtin(self, expr: BuiltinExpr) -> str:
        op = expr.op
        a = [self._emit_expr(x) for x in expr.args]
        if op == BuiltinKind.LIST_PUSH:
            return f"{a[0]}.append({self._emit_owned_expr(expr.args[1])})"
        if op == BuiltinKind.LIST_POP:
            return f"{a[0]}.pop()"
        if op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN):
            return f"len({a[0]})"
        if op == BuiltinKind.LIST_CONTAINS:
            return f"({a[1]} in {a[0]})"
        if op == BuiltinKind.LIST_SLICE:
            return f"copy.deepcopy({a[0]}[{a[1]}:{a[2]}])"
        if op == BuiltinKind.MAP_HAS:
            return f"({a[1]} in {a[0]})"
        if op == BuiltinKind.MAP_REMOVE:
            return f"{a[0]}.pop({a[1]}, None)"
        if op == BuiltinKind.MAP_KEYS:
            return f"sorted(list({a[0]}.keys()))"
        if op == BuiltinKind.MAP_GET_OR:
            return f"{a[0]}.get({a[1]}, {self._emit_owned_expr(expr.args[2])})"
        if op == BuiltinKind.STR_SUBSTR:
            return f"{a[0]}[{a[1]}:{a[2]}]"
        if op == BuiltinKind.STR_CONTAINS:
            return f"({a[1]} in {a[0]})"
        if op == BuiltinKind.STR_UPPER:
            return f"{a[0]}.upper()"
        if op == BuiltinKind.STR_LOWER:
            return f"{a[0]}.lower()"
        if op == BuiltinKind.STR_TRIM:
            return f"{a[0]}.strip()"
        if op == BuiltinKind.STR_SPLIT:
            return f"{a[0]}.split({a[1]})"
        if op == BuiltinKind.STR_JOIN:
            return f"{a[1]}.join({a[0]})"
        if op == BuiltinKind.STR_REPLACE:
            return f"{a[0]}.replace({a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CHAR_AT:
            return f"{a[0]}[{a[1]}]"
        if op == BuiltinKind.ABS:
            return f"abs({a[0]})"
        if op == BuiltinKind.MIN:
            return f"min({a[0]}, {a[1]})"
        if op == BuiltinKind.MAX:
            return f"max({a[0]}, {a[1]})"
        if op == BuiltinKind.SQRT:
            return f"math.sqrt({a[0]})"
        if op == BuiltinKind.FLOOR:
            return f"math.floor({a[0]})"
        if op == BuiltinKind.CEIL:
            return f"math.ceil({a[0]})"
        if op == BuiltinKind.TO_INT:
            return f"_pg_to_int({a[0]})"
        if op == BuiltinKind.TO_FLOAT:
            return f"float({a[0]})"
        if op == BuiltinKind.TO_STR:
            return f"_pg_fmt({a[0]})"
        raise AssertionError(f"Unhandled builtin: {op}")
