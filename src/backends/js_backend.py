"""JavaScript (Node.js ES2022) code generation backend."""

from __future__ import annotations

from backends.common import (
    JS_KEYWORDS,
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
    ListLit,
    ListType,
    LValue,
    MapLit,
    MapType,
    PrintStmt,
    Program,
    ReturnStmt,
    Stmt,
    StrLit,
    StructDef,
    StructLit,
    UnaryOp,
    UnaryOpKind,
    VarDecl,
    VarExpr,
    VarLValue,
    WhileStmt,
)


def _js_id(name: str) -> str:
    return safe_ident(name, JS_KEYWORDS)


class JSBackend:
    """Emits clean strict-mode JavaScript for Node.js."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.used_builtins = collect_used_builtins(program.functions)
        self.used_binops = collect_used_binops(program.functions)
        self.needs_print = self._has_print()
        self.needs_clone = self._uses_compound_types()
        self.needs_map_sort = self._uses_maps()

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
            if f.return_type.is_compound() or any(p.ty.is_compound() for p in f.params):
                return True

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

    def _uses_maps(self) -> bool:
        for f in self.program.functions:
            if isinstance(f.return_type, MapType) or any(isinstance(p.ty, MapType) for p in f.params):
                return True

        def scan(stmts: list[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, VarDecl) and isinstance(s.ty, MapType):
                    return True
                if isinstance(s, ForEachStmt) and isinstance(s.iterable.ty, MapType):
                    return True
                if isinstance(s, IfStmt) and (scan(s.then_body) or scan(s.else_body)):
                    return True
                if isinstance(s, (WhileStmt, ForRangeStmt, ForEachStmt)) and scan(s.body):
                    return True
            return False

        return any(scan(f.body) for f in self.program.functions)

    def emit(self) -> str:
        lines: list[str] = ['"use strict";', ""]

        if self.needs_clone:
            lines.extend([
                "function _pgClone(v) {",
                "  if (v === null || typeof v !== \"object\") return v;",
                "  if (Array.isArray(v)) return v.map(_pgClone);",
                "  if (v instanceof Map) {",
                "    const out = new Map();",
                "    for (const [k, val] of v.entries()) out.set(k, _pgClone(val));",
                "    return out;",
                "  }",
                "  const copy = Object.create(Object.getPrototypeOf(v));",
                "  for (const k of Object.keys(v)) copy[k] = _pgClone(v[k]);",
                "  return copy;",
                "}",
                "",
                "function _pgEq(a, b) {",
                "  if (a === b) return true;",
                "  if (a === null || b === null || typeof a !== \"object\" || typeof b !== \"object\") return false;",
                "  if (Array.isArray(a)) {",
                "    if (!Array.isArray(b) || a.length !== b.length) return false;",
                "    for (let i = 0; i < a.length; i++) if (!_pgEq(a[i], b[i])) return false;",
                "    return true;",
                "  }",
                "  if (a instanceof Map) {",
                "    if (!(b instanceof Map) || a.size !== b.size) return false;",
                "    for (const [k, v] of a.entries()) if (!b.has(k) || !_pgEq(v, b.get(k))) return false;",
                "    return true;",
                "  }",
                "  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;",
                "  const ka = Object.keys(a);",
                "  if (ka.length !== Object.keys(b).length) return false;",
                "  return ka.every(k => _pgEq(a[k], b[k]));",
                "}",
                "",
            ])

        if self.needs_map_sort or self.needs_print or BuiltinKind.MAP_KEYS in self.used_builtins or BuiltinKind.TO_STR in self.used_builtins:
            lines.extend([
                "function _pgSortedKeys(m) {",
                "  return [...m.keys()].sort((a, b) => {",
                "    if (typeof a === \"boolean\") return (a ? 1 : 0) - (b ? 1 : 0);",
                "    if (typeof a === \"number\") return a - b;",
                "    return a < b ? -1 : (a > b ? 1 : 0);",
                "  });",
                "}",
                "",
            ])

        if BinOpKind.FLOOR_DIV in self.used_binops:
            lines.extend([
                "function _pgFloorDiv(a, b) {",
                "  return Math.floor(a / b);",
                "}",
                "",
            ])

        if BuiltinKind.TO_INT in self.used_builtins:
            lines.extend([
                "function _pgToInt(x) {",
                "  if (typeof x === \"boolean\") return x ? 1 : 0;",
                "  if (typeof x === \"string\") return parseInt(x, 10);",
                "  return Math.trunc(x);",
                "}",
                "",
            ])

        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            lines.extend([
                "function _pgFmt(v) {",
                "  if (typeof v === \"boolean\") return v ? \"true\" : \"false\";",
                "  if (typeof v === \"number\") {",
                "    const z = v === 0 ? 0 : v;",
                "    if (Number.isInteger(z)) return String(z);",
                "    return Number(z.toPrecision(12)).toString();",
                "  }",
                "  if (typeof v === \"string\") return v;",
                "  if (Array.isArray(v)) return \"[\" + v.map(_pgFmt).join(\", \") + \"]\";",
                "  if (v instanceof Map) {",
                "    const ks = _pgSortedKeys(v);",
                "    return \"{\" + ks.map(k => _pgFmt(k) + \": \" + _pgFmt(v.get(k))).join(\", \") + \"}\";",
                "  }",
                "  if (v !== null && typeof v === \"object\") {",
                "    const parts = Object.keys(v).map(k => k + \": \" + _pgFmt(v[k]));",
                "    return v.constructor.name + \" { \" + parts.join(\", \") + \" }\";",
                "  }",
                "  return String(v);",
                "}",
                "",
            ])

        for s in self.program.structs:
            lines.extend(self._emit_struct(s))
            lines.append("")

        for fn in self.program.functions:
            lines.extend(self._emit_func(fn))
            lines.append("")

        lines.extend(["main();", ""])
        return "\n".join(lines)

    def _emit_struct(self, s: StructDef) -> list[str]:
        cname = _js_id(s.name)
        params = ", ".join(_js_id(f.name) for f in s.fields)
        out = [f"class {cname} {{", f"  constructor({params}) {{"]
        for f in s.fields:
            fn = _js_id(f.name)
            out.append(f"    this.{fn} = {fn};")
        out.append("  }")
        out.append("}")
        return out

    def _emit_func(self, fn: FuncDef) -> list[str]:
        params = ", ".join(_js_id(p.name) for p in fn.params)
        out = [f"function {_js_id(fn.name)}({params}) {{"]
        out.extend(self._emit_stmts(fn.body, 1))
        out.append("}")
        return out

    def _emit_stmts(self, stmts: list[Stmt], indent: int) -> list[str]:
        pad = "  " * indent
        out: list[str] = []
        for st in stmts:
            if isinstance(st, VarDecl):
                out.append(f"{pad}let {_js_id(st.name)} = {self._emit_owned_expr(st.init)};")
            elif isinstance(st, AssignStmt):
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    m = self._emit_lv(st.target.target)
                    k = self._emit_expr(st.target.index)
                    v = self._emit_owned_expr(st.value)
                    out.append(f"{pad}{m}.set({k}, {v});")
                else:
                    out.append(f"{pad}{self._emit_lv(st.target)} = {self._emit_owned_expr(st.value)};")
            elif isinstance(st, AugAssignStmt):
                rhs = self._emit_expr(st.value)
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    m = self._emit_lv(st.target.target)
                    k = self._emit_expr(st.target.index)
                    if st.op == BinOpKind.IDIV:
                        out.append(f"{pad}{m}.set({k}, Math.trunc({m}.get({k}) / ({rhs})));")
                    else:
                        out.append(f"{pad}{m}.set({k}, {m}.get({k}) {st.op.value} ({rhs}));")
                else:
                    lv = self._emit_lv(st.target)
                    if st.op == BinOpKind.IDIV:
                        out.append(f"{pad}{lv} = Math.trunc({lv} / ({rhs}));")
                    else:
                        out.append(f"{pad}{lv} {st.op.value}= {rhs};")
            elif isinstance(st, IfStmt):
                out.append(f"{pad}if ({self._emit_expr(st.cond)}) {{")
                out.extend(self._emit_stmts(st.then_body, indent + 1))
                else_body = st.else_body
                while len(else_body) == 1 and isinstance(else_body[0], IfStmt):
                    elif_st = else_body[0]
                    out.append(f"{pad}}} else if ({self._emit_expr(elif_st.cond)}) {{")
                    out.extend(self._emit_stmts(elif_st.then_body, indent + 1))
                    else_body = elif_st.else_body
                if else_body:
                    out.append(f"{pad}}} else {{")
                    out.extend(self._emit_stmts(else_body, indent + 1))
                out.append(f"{pad}}}")
            elif isinstance(st, WhileStmt):
                out.append(f"{pad}while ({self._emit_expr(st.cond)}) {{")
                out.extend(self._emit_stmts(st.body, indent + 1))
                out.append(f"{pad}}}")
            elif isinstance(st, ForRangeStmt):
                v = _js_id(st.var)
                s = self._emit_expr(st.start)
                e = self._emit_expr(st.end)
                cmp_op = "<=" if st.inclusive else "<"
                if st.step is None:
                    out.append(f"{pad}for (let {v} = {s}; {v} {cmp_op} {e}; {v}++) {{")
                else:
                    step_e = self._emit_expr(st.step)
                    out.append(
                        f"{pad}for (let {v} = {s}, __step = {step_e}; "
                        f"__step >= 0 ? {v} {cmp_op} {e} : {v} {'>=' if st.inclusive else '>'} {e}; "
                        f"{v} += __step) {{"
                    )
                out.extend(self._emit_stmts(st.body, indent + 1))
                out.append(f"{pad}}}")
            elif isinstance(st, ForEachStmt):
                it = self._emit_expr(st.iterable)
                if isinstance(st.iterable.ty, MapType):
                    if st.key_var is not None:
                        k_name = _js_id(st.key_var)
                        v_name = _js_id(st.var)
                        out.append(f"{pad}for (const {k_name} of _pgSortedKeys({it})) {{")
                        out.append(f"{pad}  const {v_name} = {it}.get({k_name});")
                        out.extend(self._emit_stmts(st.body, indent + 1))
                        out.append(f"{pad}}}")
                    else:
                        out.append(f"{pad}for (const {_js_id(st.var)} of _pgSortedKeys({it})) {{")
                        out.extend(self._emit_stmts(st.body, indent + 1))
                        out.append(f"{pad}}}")
                else:
                    out.append(f"{pad}for (const {_js_id(st.var)} of {it}) {{")
                    out.extend(self._emit_stmts(st.body, indent + 1))
                    out.append(f"{pad}}}")
            elif isinstance(st, BreakStmt):
                out.append(f"{pad}break;")
            elif isinstance(st, ContinueStmt):
                out.append(f"{pad}continue;")
            elif isinstance(st, ReturnStmt):
                if st.value is None:
                    out.append(f"{pad}return;")
                else:
                    out.append(f"{pad}return {self._emit_owned_expr(st.value)};")
            elif isinstance(st, ExprStmt):
                out.append(f"{pad}{self._emit_expr(st.expr)};")
            elif isinstance(st, PrintStmt):
                if not st.args:
                    out.append(f"{pad}console.log();")
                else:
                    parts = ", ".join(f"_pgFmt({self._emit_expr(a)})" for a in st.args)
                    out.append(f"{pad}console.log({parts});")
        return out

    def _emit_lv(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            return _js_id(lv.name)
        if isinstance(lv, FieldLValue):
            return f"{self._emit_lv(lv.target)}.{_js_id(lv.field_name)}"
        if isinstance(lv, IndexLValue):
            if isinstance(lv.target.ty, MapType):
                return f"{self._emit_lv(lv.target)}.get({self._emit_expr(lv.index)})"
            return f"{self._emit_lv(lv.target)}[{self._emit_expr(lv.index)}]"
        raise AssertionError(f"Unknown LValue: {lv}")

    def _emit_owned_expr(self, expr: Expr) -> str:
        raw = self._emit_expr(expr)
        if (
            expr.ty is not None
            and expr.ty.is_compound()
            and isinstance(expr, (VarExpr, FieldAccess, IndexAccess))
        ):
            return f"_pgClone({raw})"
        return raw

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            return str(expr.value)
        if isinstance(expr, FloatLit):
            return format_float_literal(expr.value)
        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLit):
            return escape_string_literal(expr.value, style="js")
        if isinstance(expr, VarExpr):
            return _js_id(expr.name)
        if isinstance(expr, ListLit):
            elems = ", ".join(self._emit_owned_expr(e) for e in expr.elems)
            return f"[{elems}]"
        if isinstance(expr, MapLit):
            entries = ", ".join(
                f"[{self._emit_expr(k)}, {self._emit_owned_expr(v)}]" for k, v in expr.entries
            )
            return f"new Map([{entries}])"
        if isinstance(expr, StructLit):
            fields = ", ".join(self._emit_owned_expr(v) for _, v in expr.fields)
            return f"new {_js_id(expr.struct_name)}({fields})"
        if isinstance(expr, FieldAccess):
            return f"{self._emit_expr(expr.obj)}.{_js_id(expr.field_name)}"
        if isinstance(expr, IndexAccess):
            if isinstance(expr.obj.ty, MapType):
                return f"{self._emit_expr(expr.obj)}.get({self._emit_expr(expr.index)})"
            return f"{self._emit_expr(expr.obj)}[{self._emit_expr(expr.index)}]"
        if isinstance(expr, UnaryOp):
            if expr.op == UnaryOpKind.NOT:
                return f"(!{self._emit_expr(expr.operand)})"
            return f"(-{self._emit_expr(expr.operand)})"
        if isinstance(expr, BinOp):
            l = self._emit_expr(expr.left)
            r = self._emit_expr(expr.right)
            if expr.op == BinOpKind.IDIV:
                return f"Math.trunc({l} / {r})"
            if expr.op == BinOpKind.FLOOR_DIV:
                return f"_pgFloorDiv({l}, {r})"
            if expr.op == BinOpKind.EQ:
                if expr.left.ty is not None and expr.left.ty.is_compound():
                    return f"_pgEq({l}, {r})"
                return f"({l} === {r})"
            if expr.op == BinOpKind.NE:
                if expr.left.ty is not None and expr.left.ty.is_compound():
                    return f"(!_pgEq({l}, {r}))"
                return f"({l} !== {r})"
            return f"({l} {expr.op.value} {r})"
        if isinstance(expr, CallExpr):
            args = ", ".join(self._emit_expr(a) for a in expr.args)
            return f"{_js_id(expr.func)}({args})"
        if isinstance(expr, BuiltinExpr):
            return self._emit_builtin(expr)
        raise AssertionError(f"Unknown expr: {expr}")

    def _emit_builtin(self, expr: BuiltinExpr) -> str:
        op = expr.op
        a = [self._emit_expr(x) for x in expr.args]
        if op == BuiltinKind.LIST_PUSH:
            return f"{a[0]}.push({self._emit_owned_expr(expr.args[1])})"
        if op == BuiltinKind.LIST_POP:
            return f"{a[0]}.pop()"
        if op in (BuiltinKind.LIST_LEN, BuiltinKind.STR_LEN):
            return f"{a[0]}.length"
        if op == BuiltinKind.LIST_CONTAINS:
            if expr.args[1].ty is not None and expr.args[1].ty.is_compound():
                return f"{a[0]}.some(__x => _pgEq(__x, {a[1]}))"
            return f"{a[0]}.includes({a[1]})"
        if op == BuiltinKind.LIST_SLICE:
            return f"{a[0]}.slice({a[1]}, {a[2]}).map(_pgClone)"
        if op == BuiltinKind.MAP_HAS:
            return f"{a[0]}.has({a[1]})"
        if op == BuiltinKind.MAP_REMOVE:
            return f"{a[0]}.delete({a[1]})"
        if op == BuiltinKind.MAP_LEN:
            return f"{a[0]}.size"
        if op == BuiltinKind.MAP_KEYS:
            return f"_pgSortedKeys({a[0]})"
        if op == BuiltinKind.MAP_GET_OR:
            return f"({a[0]}.has({a[1]}) ? _pgClone({a[0]}.get({a[1]})) : {self._emit_owned_expr(expr.args[2])})"
        if op == BuiltinKind.STR_SUBSTR:
            return f"{a[0]}.slice({a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CONTAINS:
            return f"{a[0]}.includes({a[1]})"
        if op == BuiltinKind.STR_UPPER:
            return f"{a[0]}.toUpperCase()"
        if op == BuiltinKind.STR_LOWER:
            return f"{a[0]}.toLowerCase()"
        if op == BuiltinKind.STR_TRIM:
            return f"{a[0]}.trim()"
        if op == BuiltinKind.STR_SPLIT:
            return f"{a[0]}.split({a[1]})"
        if op == BuiltinKind.STR_JOIN:
            return f"{a[0]}.join({a[1]})"
        if op == BuiltinKind.STR_REPLACE:
            return f"{a[0]}.replaceAll({a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CHAR_AT:
            return f"{a[0]}.charAt({a[1]})"
        if op == BuiltinKind.ABS:
            return f"Math.abs({a[0]})"
        if op == BuiltinKind.MIN:
            return f"Math.min({a[0]}, {a[1]})"
        if op == BuiltinKind.MAX:
            return f"Math.max({a[0]}, {a[1]})"
        if op == BuiltinKind.SQRT:
            return f"Math.sqrt({a[0]})"
        if op == BuiltinKind.FLOOR:
            return f"Math.floor({a[0]})"
        if op == BuiltinKind.CEIL:
            return f"Math.ceil({a[0]})"
        if op == BuiltinKind.TO_INT:
            return f"_pgToInt({a[0]})"
        if op == BuiltinKind.TO_FLOAT:
            return f"Number({a[0]})"
        if op == BuiltinKind.TO_STR:
            return f"_pgFmt({a[0]})"
        raise AssertionError(f"Unhandled builtin: {op}")
