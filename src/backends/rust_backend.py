"""Safe Rust code generation backend (zero unsafe, zero warnings)."""

from __future__ import annotations

from backends.common import (
    RUST_KEYWORDS,
    collect_mutated_locals,
    collect_reassigned_vars,
    collect_used_binops,
    collect_used_builtins,
    escape_string_literal,
    format_float_literal,
    safe_ident,
)
from ir.nodes import (
    BOOL_TYPE,
    FLOAT_TYPE,
    INT_TYPE,
    STR_TYPE,
    VOID_TYPE,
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
    ParamMode,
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
    expr_mentions_var,
    lvalue_root_name,
)


def _to_snake_case(name: str) -> str:
    if name.startswith("__pg_") or name.startswith("_pg_"):
        return name
    out: list[str] = []
    for i, ch in enumerate(name):
        if ch.isupper():
            if i > 0 and name[i - 1] != "_" and (name[i - 1].islower() or (i + 1 < len(name) and name[i + 1].islower())):
                out.append("_")
            out.append(ch.lower())
        else:
            out.append(ch)
    res = "".join(out)
    return res.lstrip("_") if res.startswith("__") else res


def _rs_id(name: str) -> str:
    return safe_ident(_to_snake_case(name), RUST_KEYWORDS)


def _rs_type_id(name: str) -> str:
    return safe_ident(name, RUST_KEYWORDS)


def _rs_type(ty: IRType) -> str:
    if isinstance(ty, PrimType):
        return {
            PrimKind.INT: "i64",
            PrimKind.FLOAT: "f64",
            PrimKind.BOOL: "bool",
            PrimKind.STR: "String",
            PrimKind.VOID: "()",
        }[ty.kind]
    if isinstance(ty, ListType):
        return f"Vec<{_rs_type(ty.elem)}>"
    if isinstance(ty, MapType):
        return f"BTreeMap<{_rs_type(ty.key)}, {_rs_type(ty.val)}>"
    if isinstance(ty, StructType):
        return _rs_type_id(ty.name)
    raise AssertionError(f"Unknown type: {ty}")


class RustBackend:
    """Emits clean, safe, borrow-checked Rust code (zero unsafe, zero warnings)."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.funcs = {f.name: f for f in program.functions}
        self.used_builtins = collect_used_builtins(program.functions)
        self.used_binops = collect_used_binops(program.functions)
        self.needs_print = self._has_print()
        self.needs_maps = self._uses_maps()
        self.tmp_counter = 0
        self.borrowed_params: set[str] = set()
        self.mut_vars: set[str] = set()

    def _fresh_tmp(self) -> str:
        name = f"__pg_t{self.tmp_counter}"
        self.tmp_counter += 1
        return name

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

    def _uses_maps(self) -> bool:
        for s in self.program.structs:
            if any(isinstance(f.ty, MapType) for f in s.fields):
                return True
        for f in self.program.functions:
            if isinstance(f.return_type, MapType) or any(isinstance(p.ty, MapType) for p in f.params):
                return True

        def scan(stmts: list[Stmt]) -> bool:
            for s in stmts:
                if isinstance(s, VarDecl) and isinstance(s.ty, MapType):
                    return True
                if isinstance(s, IfStmt) and (scan(s.then_body) or scan(s.else_body)):
                    return True
                if isinstance(s, (WhileStmt, ForRangeStmt, ForEachStmt)) and scan(s.body):
                    return True
            return False

        return any(scan(f.body) for f in self.program.functions)

    def emit(self) -> str:
        lines: list[str] = ["#![allow(dead_code)]", ""]
        if self.needs_maps:
            lines.append("use std::collections::BTreeMap;")
            lines.append("")

        if BinOpKind.FLOOR_DIV in self.used_binops:
            lines.extend([
                "fn _pg_fdiv(a: i64, b: i64) -> i64 {",
                "    let d = a / b;",
                "    let r = a % b;",
                "    if r != 0 && ((r < 0) != (b < 0)) { d - 1 } else { d }",
                "}",
                "",
            ])

        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            lines.extend([
                "fn _pg_fmt_f64(v: f64) -> String {",
                "    let z = if v == 0.0 { 0.0 } else { v };",
                "    if z == 0.0 {",
                '        return "0".to_string();',
                "    }",
                '    let s = format!("{:.11e}", z);',
                "    let (mant, exp_str) = s.split_once('e').unwrap();",
                "    let exp: i32 = exp_str.parse().unwrap();",
                "    let neg = mant.starts_with('-');",
                "    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();",
                "    let trimmed = digits.trim_end_matches('0');",
                "    let trimmed = if trimmed.is_empty() { \"0\" } else { trimmed };",
                "    let sign = if neg { \"-\" } else { \"\" };",
                "    if exp < -4 || exp >= 12 {",
                "        let first = &trimmed[0..1];",
                "        let rest = &trimmed[1..];",
                "        let e_sign = if exp >= 0 { \"+\" } else { \"-\" };",
                "        let e_abs = exp.abs();",
                "        if rest.is_empty() {",
                '            format!("{}{}e{}{:02}", sign, first, e_sign, e_abs)',
                "        } else {",
                '            format!("{}{}.{}e{}{:02}", sign, first, rest, e_sign, e_abs)',
                "        }",
                "    } else if exp >= 0 {",
                "        let pos = (exp as usize) + 1;",
                "        if pos >= trimmed.len() {",
                '            format!("{}{}{}", sign, trimmed, "0".repeat(pos - trimmed.len()))',
                "        } else {",
                '            format!("{}{}.{}", sign, &trimmed[..pos], &trimmed[pos..])',
                "        }",
                "    } else {",
                "        let zeros = (-exp - 1) as usize;",
                '        format!("{}0.{}{}", sign, "0".repeat(zeros), trimmed)',
                "    }",
                "}",
                "",
                "trait PgFmt {",
                "    fn pg_fmt(&self) -> String;",
                "}",
                "impl PgFmt for i64 {",
                "    fn pg_fmt(&self) -> String { self.to_string() }",
                "}",
                "impl PgFmt for f64 {",
                "    fn pg_fmt(&self) -> String { _pg_fmt_f64(*self) }",
                "}",
                "impl PgFmt for bool {",
                '    fn pg_fmt(&self) -> String { if *self { "true".to_string() } else { "false".to_string() } }',
                "}",
                "impl PgFmt for String {",
                "    fn pg_fmt(&self) -> String { self.clone() }",
                "}",
                "impl<T: PgFmt> PgFmt for Vec<T> {",
                "    fn pg_fmt(&self) -> String {",
                "        let parts: Vec<String> = self.iter().map(|x| x.pg_fmt()).collect();",
                '        format!("[{}]", parts.join(", "))',
                "    }",
                "}",
            ])
            if self.needs_maps:
                lines.extend([
                    "impl<K: PgFmt, V: PgFmt> PgFmt for BTreeMap<K, V> {",
                    "    fn pg_fmt(&self) -> String {",
                    "        let parts: Vec<String> = self.iter().map(|(k, v)| format!(\"{}: {}\", k.pg_fmt(), v.pg_fmt())).collect();",
                    '        format!("{{{}}}", parts.join(", "))',
                    "    }",
                    "}",
                ])
            lines.append("")

        for s in self.program.structs:
            lines.extend(self._emit_struct(s))
            lines.append("")

        for fn in self.program.functions:
            lines.extend(self._emit_func(fn))
            lines.append("")

        return "\n".join(lines)

    def _emit_struct(self, s: StructDef) -> list[str]:
        sname = _rs_type_id(s.name)
        out = ["#[derive(Debug, Clone, PartialEq)]", f"struct {sname} {{"]
        for f in s.fields:
            out.append(f"    {_rs_id(f.name)}: {_rs_type(f.ty)},")
        out.append("}")
        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            out.append(f"impl PgFmt for {sname} {{")
            out.append("    fn pg_fmt(&self) -> String {")
            if not s.fields:
                out.append(f'        "{sname} {{  }}".to_string()')
            else:
                parts = ", ".join(f"{f.name}: {{}}" for f in s.fields)
                args = ", ".join(f"self.{_rs_id(f.name)}.pg_fmt()" for f in s.fields)
                out.append(f'        format!("{sname} {{{{ {parts} }}}}", {args})')
            out.append("    }")
            out.append("}")
        return out

    def _collect_inout_mutated(self, stmts: list[Stmt]) -> set[str]:
        out = collect_mutated_locals(stmts)

        def scan_expr(e: Expr) -> None:
            if isinstance(e, CallExpr):
                callee = self.funcs.get(e.func)
                if callee:
                    for p, arg in zip(callee.params, e.args):
                        if p.mode == ParamMode.INOUT and isinstance(arg, VarExpr):
                            out.add(arg.name)
                for a in e.args:
                    scan_expr(a)
            elif isinstance(e, BuiltinExpr):
                for a in e.args:
                    scan_expr(a)
            elif isinstance(e, ListLit):
                for x in e.elems:
                    scan_expr(x)
            elif isinstance(e, MapLit):
                for k, v in e.entries:
                    scan_expr(k)
                    scan_expr(v)
            elif isinstance(e, StructLit):
                for _, v in e.fields:
                    scan_expr(v)
            elif isinstance(e, FieldAccess):
                scan_expr(e.obj)
            elif isinstance(e, IndexAccess):
                scan_expr(e.obj)
                scan_expr(e.index)
            elif isinstance(e, UnaryOp):
                scan_expr(e.operand)
            elif isinstance(e, BinOp):
                scan_expr(e.left)
                scan_expr(e.right)

        def scan_stmts(ss: list[Stmt]) -> None:
            for st in ss:
                if isinstance(st, VarDecl):
                    scan_expr(st.init)
                elif isinstance(st, (AssignStmt, AugAssignStmt)):
                    scan_expr(st.value)
                elif isinstance(st, IfStmt):
                    scan_expr(st.cond)
                    scan_stmts(st.then_body)
                    scan_stmts(st.else_body)
                elif isinstance(st, WhileStmt):
                    scan_expr(st.cond)
                    scan_stmts(st.body)
                elif isinstance(st, ForRangeStmt):
                    scan_expr(st.start)
                    scan_expr(st.end)
                    if st.step:
                        scan_expr(st.step)
                    scan_stmts(st.body)
                elif isinstance(st, ForEachStmt):
                    scan_expr(st.iterable)
                    scan_stmts(st.body)
                elif isinstance(st, ReturnStmt) and st.value:
                    scan_expr(st.value)
                elif isinstance(st, ExprStmt):
                    scan_expr(st.expr)
                elif isinstance(st, PrintStmt):
                    for a in st.args:
                        scan_expr(a)

        scan_stmts(stmts)
        return out

    def _emit_func(self, fn: FuncDef) -> list[str]:
        self.tmp_counter = 0
        self.mut_vars = self._collect_inout_mutated(fn.body)
        reassigned = collect_reassigned_vars(fn.body)
        self.borrowed_params = set()
        param_strs: list[str] = []
        shadow_clones: list[str] = []

        for p in fn.params:
            pname = _rs_id(p.name)
            ptype = _rs_type(p.ty)
            if p.mode == ParamMode.INOUT:
                param_strs.append(f"{pname}: &mut {ptype}")
            elif p.ty.is_copy():
                mut_kw = "mut " if p.name in self.mut_vars else ""
                param_strs.append(f"{mut_kw}{pname}: {ptype}")
            else:
                param_strs.append(f"{pname}: &{ptype}")
                if p.name in reassigned:
                    shadow_clones.append(f"    let mut {pname}: {ptype} = {pname}.clone();")
                else:
                    self.borrowed_params.add(p.name)

        ret_str = "" if fn.return_type == VOID_TYPE or fn.name == "main" else f" -> {_rs_type(fn.return_type)}"
        out = [f"fn {_rs_id(fn.name)}({', '.join(param_strs)}){ret_str} {{"]
        out.extend(shadow_clones)
        out.extend(self._emit_stmts(fn.body, 1, is_main=(fn.name == "main")))
        out.append("}")
        return out

    def _emit_stmts(self, stmts: list[Stmt], indent: int, is_main: bool = False) -> list[str]:
        pad = "    " * indent
        out: list[str] = []
        for st in stmts:
            if isinstance(st, VarDecl):
                mut_kw = "mut " if st.name in self.mut_vars else ""
                ty_str = f": {_rs_type(st.ty)}" if st.ty else ""
                out.append(f"{pad}let {mut_kw}{_rs_id(st.name)}{ty_str} = {self._emit_owned_expr(st.init, top=True)};")
            elif isinstance(st, AssignStmt):
                root = lvalue_root_name(st.target)
                hoisted_val = self._emit_owned_expr(st.value, top=True)
                if expr_mentions_var(st.value, root) and not isinstance(st.target, VarLValue):
                    tmp = self._fresh_tmp()
                    out.append(f"{pad}let {tmp} = {hoisted_val};")
                    hoisted_val = tmp
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    m = self._emit_lv(st.target.target)
                    k = self._emit_owned_expr(st.target.index, top=True)
                    if expr_mentions_var(st.target.index, root):
                        tk = self._fresh_tmp()
                        out.append(f"{pad}let {tk} = {k};")
                        k = tk
                    out.append(f"{pad}{m}.insert({k}, {hoisted_val});")
                else:
                    if isinstance(st.target, IndexLValue) and expr_mentions_var(st.target.index, root):
                        ti = self._fresh_tmp()
                        out.append(f"{pad}let {ti} = {self._emit_expr_noparens(st.target.index)};")
                        lv_str = f"{self._emit_lv(st.target.target)}[({ti}) as usize]"
                    else:
                        lv_str = self._emit_lv(st.target)
                    out.append(f"{pad}{lv_str} = {hoisted_val};")
            elif isinstance(st, AugAssignStmt):
                root = lvalue_root_name(st.target)
                rhs = self._emit_expr_noparens(st.value)
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    m = self._emit_lv(st.target.target)
                    k_expr = st.target.index
                    tk = self._fresh_tmp()
                    tv = self._fresh_tmp()
                    out.append(f"{pad}let {tk} = {self._emit_owned_expr(k_expr, top=True)};")
                    out.append(f"{pad}let {tv} = {rhs};")
                    out.append(f"{pad}if let Some(__v) = {m}.get_mut(&{tk}) {{ *__v {st.op.value}= {tv}; }}")
                else:
                    if expr_mentions_var(st.value, root) and not isinstance(st.target, VarLValue):
                        tv = self._fresh_tmp()
                        out.append(f"{pad}let {tv} = {rhs};")
                        rhs = tv
                    lv_str = self._emit_lv(st.target)
                    if st.op == BinOpKind.ADD and st.target.ty == STR_TYPE:
                        out.append(f"{pad}{lv_str}.push_str(&{rhs});")
                    else:
                        out.append(f"{pad}{lv_str} {st.op.value}= {rhs};")
            elif isinstance(st, IfStmt):
                out.append(f"{pad}if {self._emit_expr_noparens(st.cond)} {{")
                out.extend(self._emit_stmts(st.then_body, indent + 1, is_main))
                else_body = st.else_body
                while len(else_body) == 1 and isinstance(else_body[0], IfStmt):
                    elif_st = else_body[0]
                    out.append(f"{pad}}} else if {self._emit_expr_noparens(elif_st.cond)} {{")
                    out.extend(self._emit_stmts(elif_st.then_body, indent + 1, is_main))
                    else_body = elif_st.else_body
                if else_body:
                    out.append(f"{pad}}} else {{")
                    out.extend(self._emit_stmts(else_body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, WhileStmt):
                out.append(f"{pad}while {self._emit_expr_noparens(st.cond)} {{")
                out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, ForRangeStmt):
                v = _rs_id(st.var)
                s = self._emit_expr_noparens(st.start)
                e = self._emit_expr_noparens(st.end)
                if st.step is None:
                    dots = "..=" if st.inclusive else ".."
                    out.append(f"{pad}for {v} in ({s}){dots}({e}) {{")
                    out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                    out.append(f"{pad}}}")
                else:
                    cur_tmp = self._fresh_tmp()
                    end_tmp = self._fresh_tmp()
                    step_tmp = self._fresh_tmp()
                    cmp_pos = "<=" if st.inclusive else "<"
                    cmp_neg = ">=" if st.inclusive else ">"
                    out.append(f"{pad}{{")
                    out.append(f"{pad}    let mut {cur_tmp}: i64 = {s};")
                    out.append(f"{pad}    let {end_tmp}: i64 = {e};")
                    out.append(f"{pad}    let {step_tmp}: i64 = {self._emit_expr_noparens(st.step)};")
                    out.append(f"{pad}    while if {step_tmp} >= 0 {{ {cur_tmp} {cmp_pos} {end_tmp} }} else {{ {cur_tmp} {cmp_neg} {end_tmp} }} {{")
                    out.append(f"{pad}        let {v}: i64 = {cur_tmp};")
                    out.append(f"{pad}        {cur_tmp} += {step_tmp};")
                    out.extend(self._emit_stmts(st.body, indent + 2, is_main))
                    out.append(f"{pad}    }}")
                    out.append(f"{pad}}}")
            elif isinstance(st, ForEachStmt):
                it = self._emit_expr(st.iterable)
                if isinstance(st.iterable.ty, MapType):
                    if st.key_var is not None:
                        out.append(f"{pad}for ({_rs_id(st.key_var)}, {_rs_id(st.var)}) in ({it}).iter().map(|(k, v)| (k.clone(), v.clone())) {{")
                    else:
                        out.append(f"{pad}for {_rs_id(st.var)} in ({it}).keys().cloned() {{")
                else:
                    out.append(f"{pad}for {_rs_id(st.var)} in ({it}).iter().cloned() {{")
                out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, BreakStmt):
                out.append(f"{pad}break;")
            elif isinstance(st, ContinueStmt):
                out.append(f"{pad}continue;")
            elif isinstance(st, ReturnStmt):
                if st.value is None or is_main:
                    out.append(f"{pad}return;")
                else:
                    out.append(f"{pad}return {self._emit_owned_expr(st.value, top=True)};")
            elif isinstance(st, ExprStmt):
                self._emit_expr_stmt(st.expr, pad, out)
            elif isinstance(st, PrintStmt):
                if not st.args:
                    out.append(f"{pad}println!();")
                else:
                    fmt_str = " ".join("{}" for _ in st.args)
                    args = ", ".join(f"{self._emit_expr(a)}.pg_fmt()" for a in st.args)
                    out.append(f'{pad}println!("{fmt_str}", {args});')
        return out

    def _emit_expr_stmt(self, expr: Expr, pad: str, out: list[str]) -> None:
        if isinstance(expr, BuiltinExpr) and expr.op in (
            BuiltinKind.LIST_PUSH, BuiltinKind.MAP_REMOVE
        ):
            target = expr.args[0]
            if isinstance(target, VarExpr) and expr_mentions_var(expr.args[1], target.name):
                tmp = self._fresh_tmp()
                arg_val = self._emit_owned_expr(expr.args[1], top=True) if expr.op == BuiltinKind.LIST_PUSH else self._emit_borrow(expr.args[1])
                out.append(f"{pad}let {tmp} = {arg_val};")
                tname = _rs_id(target.name)
                if expr.op == BuiltinKind.LIST_PUSH:
                    out.append(f"{pad}{tname}.push({tmp});")
                else:
                    out.append(f"{pad}{tname}.remove(&{tmp});")
                return
        if isinstance(expr, CallExpr):
            callee = self.funcs.get(expr.func)
            if callee:
                inout_vars = {
                    arg.name
                    for p, arg in zip(callee.params, expr.args)
                    if p.mode == ParamMode.INOUT and isinstance(arg, VarExpr)
                }
                if inout_vars:
                    arg_strs: list[str] = []
                    for p, arg in zip(callee.params, expr.args):
                        if p.mode == ParamMode.INOUT:
                            arg_strs.append(self._emit_mut_borrow(arg))
                        elif any(expr_mentions_var(arg, v) for v in inout_vars):
                            tmp = self._fresh_tmp()
                            out.append(f"{pad}let {tmp} = {self._emit_owned_expr(arg)};")
                            arg_strs.append(tmp if p.ty.is_copy() else f"&{tmp}")
                        else:
                            arg_strs.append(self._emit_call_arg(p.mode, p.ty, arg))
                    out.append(f"{pad}{_rs_id(expr.func)}({', '.join(arg_strs)});")
                    return
        out.append(f"{pad}{self._emit_expr(expr)};")

    def _emit_lv(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            return _rs_id(lv.name)
        if isinstance(lv, FieldLValue):
            return f"{self._emit_lv(lv.target)}.{_rs_id(lv.field_name)}"
        if isinstance(lv, IndexLValue):
            return f"{self._emit_lv(lv.target)}[({self._emit_expr(lv.index)}) as usize]"
        raise AssertionError(f"Unknown LValue: {lv}")

    def _emit_borrow(self, expr: Expr) -> str:
        if isinstance(expr, VarExpr) and expr.name in self.borrowed_params:
            return _rs_id(expr.name)
        return f"&({self._emit_expr(expr)})"

    def _emit_mut_borrow(self, expr: Expr) -> str:
        # If expr is an already-&mut param, passing `name` directly reborrows `&mut T`
        if isinstance(expr, VarExpr):
            return f"&mut {_rs_id(expr.name)}"
        return f"&mut ({self._emit_expr(expr)})"

    def _emit_call_arg(self, mode: ParamMode, ty: IRType, arg: Expr) -> str:
        if mode == ParamMode.INOUT:
            return self._emit_mut_borrow(arg)
        if ty.is_copy():
            return self._emit_expr_noparens(arg)
        if isinstance(arg, VarExpr) and arg.name in self.borrowed_params:
            return _rs_id(arg.name)
        return f"&({self._emit_expr_noparens(arg)})"

    def _emit_expr_noparens(self, expr: Expr) -> str:
        s = self._emit_expr(expr)
        if isinstance(expr, (BinOp, UnaryOp)) and s.startswith("(") and s.endswith(")"):
            return s[1:-1]
        return s

    def _emit_recv(self, expr: Expr) -> str:
        s = self._emit_expr(expr)
        if isinstance(expr, IntLit) and expr.value < 0:
            return f"({s})"
        if isinstance(expr, (BinOp, UnaryOp)) and not (s.startswith("(") and s.endswith(")")):
            return f"({s})"
        return s

    def _emit_owned_expr(self, expr: Expr, top: bool = False) -> str:
        raw = self._emit_expr_noparens(expr) if top else self._emit_expr(expr)
        if expr.ty is not None and not expr.ty.is_copy():
            if isinstance(expr, (VarExpr, FieldAccess)):
                return f"{raw}.clone()"
            if isinstance(expr, IndexAccess):
                # Vec index returns place, Map index already clones via get().cloned()
                if isinstance(expr.obj.ty, ListType):
                    return f"{raw}.clone()"
        return raw

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            return f"{expr.value}_i64" if expr.value < 0 else str(expr.value)
        if isinstance(expr, FloatLit):
            return format_float_literal(expr.value)
        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLit):
            return f"{escape_string_literal(expr.value, style='rust')}.to_string()"
        if isinstance(expr, VarExpr):
            return _rs_id(expr.name)
        if isinstance(expr, ListLit):
            elems = ", ".join(self._emit_owned_expr(e) for e in expr.elems)
            return f"vec![{elems}]"
        if isinstance(expr, MapLit):
            if not expr.entries:
                return "BTreeMap::new()"
            entries = ", ".join(
                f"({self._emit_owned_expr(k)}, {self._emit_owned_expr(v)})" for k, v in expr.entries
            )
            return f"BTreeMap::from([{entries}])"
        if isinstance(expr, StructLit):
            fields = ", ".join(
                f"{_rs_id(k)}: {self._emit_owned_expr(v)}" for k, v in expr.fields
            )
            return f"{_rs_type_id(expr.struct_name)} {{ {fields} }}"
        if isinstance(expr, FieldAccess):
            return f"{self._emit_expr(expr.obj)}.{_rs_id(expr.field_name)}"
        if isinstance(expr, IndexAccess):
            if isinstance(expr.obj.ty, MapType):
                k_borrow = self._emit_borrow(expr.index)
                return f"{self._emit_expr(expr.obj)}.get({k_borrow}).expect(\"missing map key\").clone()"
            return f"{self._emit_expr(expr.obj)}[({self._emit_expr(expr.index)}) as usize]"
        if isinstance(expr, UnaryOp):
            if expr.op == UnaryOpKind.NOT:
                return f"(!{self._emit_expr(expr.operand)})"
            return f"(-{self._emit_expr(expr.operand)})"
        if isinstance(expr, BinOp):
            l = self._emit_expr(expr.left)
            r = self._emit_expr(expr.right)
            if expr.left.ty == STR_TYPE and expr.right.ty == STR_TYPE and expr.op == BinOpKind.ADD:
                lb = self._emit_borrow(expr.left)
                rb = self._emit_borrow(expr.right)
                return f'format!("{{}}{{}}", {lb}, {rb})'
            if expr.op == BinOpKind.IDIV:
                return f"({l} / {r})"
            if expr.op == BinOpKind.FLOOR_DIV:
                return f"_pg_fdiv({l}, {r})"
            if expr.op == BinOpKind.FDIV:
                return f"({l} / {r})"
            return f"({l} {expr.op.value} {r})"
        if isinstance(expr, CallExpr):
            callee = self.funcs[expr.func]
            args = ", ".join(
                self._emit_call_arg(p.mode, p.ty, a) for p, a in zip(callee.params, expr.args)
            )
            return f"{_rs_id(expr.func)}({args})"
        if isinstance(expr, BuiltinExpr):
            return self._emit_builtin(expr)
        raise AssertionError(f"Unknown expr: {expr}")

    def _emit_builtin(self, expr: BuiltinExpr) -> str:
        op = expr.op
        args = expr.args
        a = [self._emit_expr(x) for x in args]
        if op == BuiltinKind.LIST_PUSH:
            return f"{a[0]}.push({self._emit_owned_expr(args[1])})"
        if op == BuiltinKind.LIST_POP:
            return f'{a[0]}.pop().expect("pop from empty list")'
        if op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN):
            return f"({a[0]}.len() as i64)"
        if op == BuiltinKind.STR_LEN:
            return f"({a[0]}.chars().count() as i64)"
        if op == BuiltinKind.LIST_CONTAINS:
            return f"{a[0]}.contains({self._emit_borrow(args[1])})"
        if op == BuiltinKind.LIST_SLICE:
            return f"{a[0]}[({a[1]}) as usize..({a[2]}) as usize].to_vec()"
        if op == BuiltinKind.MAP_HAS:
            return f"{a[0]}.contains_key({self._emit_borrow(args[1])})"
        if op == BuiltinKind.MAP_REMOVE:
            return f"{{ let _ = {a[0]}.remove({self._emit_borrow(args[1])}); }}"
        if op == BuiltinKind.MAP_KEYS:
            return f"{a[0]}.keys().cloned().collect::<Vec<_>>()"
        if op == BuiltinKind.MAP_GET_OR:
            return f"{a[0]}.get({self._emit_borrow(args[1])}).cloned().unwrap_or_else(|| {self._emit_owned_expr(args[2])})"
        if op == BuiltinKind.STR_SUBSTR:
            return f"{a[0]}.chars().skip(({a[1]}) as usize).take((({a[2]}) - ({a[1]})).max(0) as usize).collect::<String>()"
        if op == BuiltinKind.STR_CONTAINS:
            return f"{a[0]}.contains({self._emit_borrow(args[1])}.as_str())"
        if op == BuiltinKind.STR_UPPER:
            return f"{a[0]}.to_uppercase()"
        if op == BuiltinKind.STR_LOWER:
            return f"{a[0]}.to_lowercase()"
        if op == BuiltinKind.STR_TRIM:
            return f"{a[0]}.trim().to_string()"
        if op == BuiltinKind.STR_SPLIT:
            return (
                f'{{ let __sep_v = {self._emit_expr(args[1])}; let __sep = __sep_v.as_str(); '
                f'if __sep.is_empty() {{ {a[0]}.chars().map(|c| c.to_string()).collect::<Vec<String>>() }} '
                f'else {{ {a[0]}.split(__sep).map(|s| s.to_string()).collect::<Vec<String>>() }} }}'
            )
        if op == BuiltinKind.STR_JOIN:
            return f"{a[0]}.join({self._emit_borrow(args[1])}.as_str())"
        if op == BuiltinKind.STR_REPLACE:
            return f"{a[0]}.replace({self._emit_borrow(args[1])}.as_str(), {self._emit_borrow(args[2])}.as_str())"
        if op == BuiltinKind.STR_CHAR_AT:
            return f"{a[0]}.chars().nth(({a[1]}) as usize).map(|c| c.to_string()).unwrap_or_default()"
        if op == BuiltinKind.ABS:
            return f"{self._emit_recv(args[0])}.abs()"
        if op == BuiltinKind.MIN:
            if expr.ty == FLOAT_TYPE:
                return f"{self._emit_recv(args[0])}.min({self._emit_expr_noparens(args[1])})"
            return f"std::cmp::min({self._emit_expr_noparens(args[0])}, {self._emit_expr_noparens(args[1])})"
        if op == BuiltinKind.MAX:
            if expr.ty == FLOAT_TYPE:
                return f"{self._emit_recv(args[0])}.max({self._emit_expr_noparens(args[1])})"
            return f"std::cmp::max({self._emit_expr_noparens(args[0])}, {self._emit_expr_noparens(args[1])})"
        if op == BuiltinKind.SQRT:
            return f"{self._emit_recv(args[0])}.sqrt()"
        if op == BuiltinKind.FLOOR:
            return f"({self._emit_recv(args[0])}.floor() as i64)"
        if op == BuiltinKind.CEIL:
            return f"({self._emit_recv(args[0])}.ceil() as i64)"
        if op == BuiltinKind.TO_INT:
            if args[0].ty == STR_TYPE:
                return f'{a[0]}.trim().parse::<i64>().expect("invalid int")'
            if args[0].ty == BOOL_TYPE:
                return f"(if {a[0]} {{ 1_i64 }} else {{ 0_i64 }})"
            return f"(({a[0]}) as i64)"
        if op == BuiltinKind.TO_FLOAT:
            if args[0].ty == STR_TYPE:
                return f'{a[0]}.trim().parse::<f64>().expect("invalid float")'
            return f"(({a[0]}) as f64)"
        if op == BuiltinKind.TO_STR:
            return f"({a[0]}).pg_fmt()"
        raise AssertionError(f"Unhandled builtin: {op}")
