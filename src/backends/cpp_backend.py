"""C++20 code generation backend (strict -Wall -Wextra -Werror clean)."""

from __future__ import annotations

from backends.common import (
    CPP_KEYWORDS,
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
)


def _cpp_id(name: str) -> str:
    return safe_ident(name, CPP_KEYWORDS)


def _cpp_type(ty: IRType) -> str:
    if isinstance(ty, PrimType):
        return {
            PrimKind.INT: "int64_t",
            PrimKind.FLOAT: "double",
            PrimKind.BOOL: "bool",
            PrimKind.STR: "std::string",
            PrimKind.VOID: "void",
        }[ty.kind]
    if isinstance(ty, ListType):
        return f"std::vector<{_cpp_type(ty.elem)}>"
    if isinstance(ty, MapType):
        return f"std::map<{_cpp_type(ty.key)}, {_cpp_type(ty.val)}>"
    if isinstance(ty, StructType):
        return _cpp_id(ty.name)
    raise AssertionError(f"Unknown type: {ty}")


class CppBackend:
    """Emits clean C++20 code compatible with -Wall -Wextra -Werror."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.used_builtins = collect_used_builtins(program.functions)
        self.used_binops = collect_used_binops(program.functions)
        self.needs_print = self._has_print()
        self.tmp_counter = 0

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

    def emit(self) -> str:
        lines: list[str] = [
            "#include <algorithm>",
            "#include <cctype>",
            "#include <cmath>",
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <iostream>",
            "#include <map>",
            "#include <sstream>",
            "#include <string>",
            "#include <vector>",
            "",
        ]

        if BinOpKind.FLOOR_DIV in self.used_binops:
            lines.extend([
                "inline int64_t _pg_fdiv(int64_t a, int64_t b) {",
                "    int64_t d = a / b;",
                "    int64_t r = a % b;",
                "    return (r != 0 && ((r < 0) != (b < 0))) ? (d - 1) : d;",
                "}",
                "",
            ])

        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            for s in self.program.structs:
                lines.append(f"struct {_cpp_id(s.name)};")
            if self.program.structs:
                lines.append("")
            lines.extend([
                "inline std::string _pg_fmt(int64_t v) { return std::to_string(v); }",
                "inline std::string _pg_fmt(bool v) { return v ? \"true\" : \"false\"; }",
                "inline std::string _pg_fmt(const std::string& v) { return v; }",
                "inline std::string _pg_fmt(double v) {",
                "    double z = (v == 0.0) ? 0.0 : v;",
                "    char buf[64];",
                '    std::snprintf(buf, sizeof(buf), "%.12g", z);',
                "    return std::string(buf);",
                "}",
                "template <typename T>",
                "inline std::string _pg_fmt(const std::vector<T>& v);",
                "template <typename K, typename V>",
                "inline std::string _pg_fmt(const std::map<K, V>& m);",
            ])
            for s in self.program.structs:
                lines.append(f"inline std::string _pg_fmt(const {_cpp_id(s.name)}& s);")
            lines.append("")

        # Struct definitions
        for s in self.program.structs:
            lines.extend(self._emit_struct(s))
            lines.append("")

        # Template & struct format implementations
        if self.needs_print or BuiltinKind.TO_STR in self.used_builtins:
            lines.extend([
                "template <typename T>",
                "inline std::string _pg_fmt(const std::vector<T>& v) {",
                '    std::string out = "[";',
                "    for (size_t i = 0; i < v.size(); i++) {",
                '        if (i > 0) out += ", ";',
                "        out += _pg_fmt(v[i]);",
                "    }",
                '    out += "]";',
                "    return out;",
                "}",
                "template <typename K, typename V>",
                "inline std::string _pg_fmt(const std::map<K, V>& m) {",
                '    std::string out = "{";',
                "    bool first = true;",
                "    for (const auto& kv : m) {",
                '        if (!first) out += ", ";',
                "        first = false;",
                '        out += _pg_fmt(kv.first) + ": " + _pg_fmt(kv.second);',
                "    }",
                '    out += "}";',
                "    return out;",
                "}",
            ])
            for s in self.program.structs:
                sname = _cpp_id(s.name)
                lines.append(f"inline std::string _pg_fmt(const {sname}& s) {{")
                if not s.fields:
                    lines.append(f'    (void)s; return "{sname} {{  }}";')
                else:
                    lines.append(f'    std::string out = "{sname} {{ ";')
                    for idx, f in enumerate(s.fields):
                        sep = "" if idx == 0 else ', "'
                        if idx > 0:
                            lines.append('    out += ", ";')
                        lines.append(f'    out += "{f.name}: " + _pg_fmt(s.{_cpp_id(f.name)});')
                    lines.append('    out += " }";')
                    lines.append("    return out;")
                lines.append("}")
            lines.append("")

        # String / list / map helper functions (only if used)
        if BuiltinKind.STR_UPPER in self.used_builtins:
            lines.extend([
                "inline std::string _pg_upper(std::string s) {",
                "    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));",
                "    return s;",
                "}",
                "",
            ])
        if BuiltinKind.STR_LOWER in self.used_builtins:
            lines.extend([
                "inline std::string _pg_lower(std::string s) {",
                "    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));",
                "    return s;",
                "}",
                "",
            ])
        if BuiltinKind.STR_TRIM in self.used_builtins:
            lines.extend([
                "inline std::string _pg_trim(const std::string& s) {",
                "    size_t a = 0;",
                "    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;",
                "    size_t b = s.size();",
                "    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;",
                "    return s.substr(a, b - a);",
                "}",
                "",
            ])
        if BuiltinKind.STR_SPLIT in self.used_builtins:
            lines.extend([
                "inline std::vector<std::string> _pg_split(const std::string& s, const std::string& sep) {",
                "    std::vector<std::string> out;",
                "    if (sep.empty()) {",
                "        for (char c : s) out.push_back(std::string(1, c));",
                "        return out;",
                "    }",
                "    size_t pos = 0;",
                "    while (true) {",
                "        size_t idx = s.find(sep, pos);",
                "        if (idx == std::string::npos) {",
                "            out.push_back(s.substr(pos));",
                "            break;",
                "        }",
                "        out.push_back(s.substr(pos, idx - pos));",
                "        pos = idx + sep.size();",
                "    }",
                "    return out;",
                "}",
                "",
            ])
        if BuiltinKind.STR_JOIN in self.used_builtins:
            lines.extend([
                "inline std::string _pg_join(const std::vector<std::string>& parts, const std::string& sep) {",
                "    std::string out;",
                "    for (size_t i = 0; i < parts.size(); i++) {",
                "        if (i > 0) out += sep;",
                "        out += parts[i];",
                "    }",
                "    return out;",
                "}",
                "",
            ])
        if BuiltinKind.STR_REPLACE in self.used_builtins:
            lines.extend([
                "inline std::string _pg_replace(std::string s, const std::string& old_s, const std::string& new_s) {",
                "    if (old_s.empty()) return s;",
                "    size_t pos = 0;",
                "    while ((pos = s.find(old_s, pos)) != std::string::npos) {",
                "        s.replace(pos, old_s.size(), new_s);",
                "        pos += new_s.size();",
                "    }",
                "    return s;",
                "}",
                "",
            ])
        if BuiltinKind.STR_SUBSTR in self.used_builtins:
            lines.extend([
                "inline std::string _pg_substr(const std::string& s, int64_t a, int64_t b) {",
                "    int64_t n = static_cast<int64_t>(s.size());",
                "    int64_t lo = std::max<int64_t>(0, std::min(a, n));",
                "    int64_t hi = std::max<int64_t>(lo, std::min(b, n));",
                "    return s.substr(static_cast<size_t>(lo), static_cast<size_t>(hi - lo));",
                "}",
                "",
            ])
        if BuiltinKind.STR_CHAR_AT in self.used_builtins:
            lines.extend([
                "inline std::string _pg_char_at(const std::string& s, int64_t idx) {",
                "    if (idx < 0 || static_cast<size_t>(idx) >= s.size()) return std::string();",
                "    return std::string(1, s[static_cast<size_t>(idx)]);",
                "}",
                "",
            ])
        if BuiltinKind.LIST_SLICE in self.used_builtins:
            lines.extend([
                "template <typename T>",
                "inline std::vector<T> _pg_slice(const std::vector<T>& v, int64_t a, int64_t b) {",
                "    int64_t n = static_cast<int64_t>(v.size());",
                "    int64_t lo = std::max<int64_t>(0, std::min(a, n));",
                "    int64_t hi = std::max<int64_t>(lo, std::min(b, n));",
                "    return std::vector<T>(v.begin() + lo, v.begin() + hi);",
                "}",
                "",
            ])
        if BuiltinKind.LIST_POP in self.used_builtins:
            lines.extend([
                "template <typename T>",
                "inline T _pg_pop(std::vector<T>& v) {",
                "    T val = std::move(v.back());",
                "    v.pop_back();",
                "    return val;",
                "}",
                "",
            ])
        if BuiltinKind.MAP_KEYS in self.used_builtins:
            lines.extend([
                "template <typename K, typename V>",
                "inline std::vector<K> _pg_map_keys(const std::map<K, V>& m) {",
                "    std::vector<K> keys;",
                "    keys.reserve(m.size());",
                "    for (const auto& kv : m) keys.push_back(kv.first);",
                "    return keys;",
                "}",
                "",
            ])
        if BuiltinKind.MAP_GET_OR in self.used_builtins:
            lines.extend([
                "template <typename K, typename V>",
                "inline V _pg_map_get_or(const std::map<K, V>& m, const K& k, const V& def) {",
                "    auto it = m.find(k);",
                "    return (it != m.end()) ? it->second : def;",
                "}",
                "",
            ])

        # Forward declarations for functions (handles mutual recursion)
        for fn in self.program.functions:
            if fn.name != "main":
                lines.append(self._func_sig(fn, for_decl=True) + ";")
        if len(self.program.functions) > 1:
            lines.append("")

        for fn in self.program.functions:
            lines.extend(self._emit_func(fn))
            lines.append("")

        return "\n".join(lines)

    def _emit_struct(self, s: StructDef) -> list[str]:
        sname = _cpp_id(s.name)
        out = [f"struct {sname} {{"]
        for f in s.fields:
            out.append(f"    {_cpp_type(f.ty)} {_cpp_id(f.name)};")
        out.append(f"    bool operator==(const {sname}&) const = default;")
        out.append("};")
        return out

    def _func_sig(self, fn: FuncDef, for_decl: bool = False) -> str:
        reassigned = collect_reassigned_vars(fn.body)
        params: list[str] = []
        for p in fn.params:
            pname = _cpp_id(p.name)
            pty = _cpp_type(p.ty)
            if p.mode == ParamMode.INOUT:
                params.append(f"{pty}& {pname}")
            elif p.ty.is_copy() or p.name in reassigned:
                params.append(f"{pty} {pname}")
            else:
                params.append(f"const {pty}& {pname}")
        if fn.name == "main":
            return "int main()"
        ret = _cpp_type(fn.return_type)
        return f"{ret} {_cpp_id(fn.name)}({', '.join(params)})"

    def _emit_func(self, fn: FuncDef) -> list[str]:
        self.tmp_counter = 0
        out = [self._func_sig(fn) + " {"]
        for p in fn.params:
            if not self._param_mentioned(p.name, fn.body):
                out.append(f"    (void){_cpp_id(p.name)};")
        is_main = fn.name == "main"
        out.extend(self._emit_stmts(fn.body, 1, is_main=is_main))
        if is_main:
            out.append("    return 0;")
        out.append("}")
        return out

    def _param_mentioned(self, name: str, stmts: list[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, VarDecl) and expr_mentions_var(st.init, name):
                return True
            if isinstance(st, (AssignStmt, AugAssignStmt)):
                from ir.nodes import lvalue_root_name
                if lvalue_root_name(st.target) == name or expr_mentions_var(st.value, name):
                    return True
            if isinstance(st, IfStmt) and (
                expr_mentions_var(st.cond, name)
                or self._param_mentioned(name, st.then_body)
                or self._param_mentioned(name, st.else_body)
            ):
                return True
            if isinstance(st, WhileStmt) and (
                expr_mentions_var(st.cond, name) or self._param_mentioned(name, st.body)
            ):
                return True
            if isinstance(st, ForRangeStmt) and (
                expr_mentions_var(st.start, name)
                or expr_mentions_var(st.end, name)
                or (st.step and expr_mentions_var(st.step, name))
                or self._param_mentioned(name, st.body)
            ):
                return True
            if isinstance(st, ForEachStmt) and (
                expr_mentions_var(st.iterable, name) or self._param_mentioned(name, st.body)
            ):
                return True
            if isinstance(st, ReturnStmt) and st.value and expr_mentions_var(st.value, name):
                return True
            if isinstance(st, ExprStmt) and expr_mentions_var(st.expr, name):
                return True
            if isinstance(st, PrintStmt) and any(expr_mentions_var(a, name) for a in st.args):
                return True
        return False

    def _emit_stmts(self, stmts: list[Stmt], indent: int, is_main: bool = False) -> list[str]:
        pad = "    " * indent
        out: list[str] = []
        for st in stmts:
            if isinstance(st, VarDecl):
                ty_str = _cpp_type(st.ty) if st.ty else "auto"
                out.append(f"{pad}{ty_str} {_cpp_id(st.name)} = {self._emit_expr(st.init)};")
            elif isinstance(st, AssignStmt):
                out.append(f"{pad}{self._emit_lv(st.target)} = {self._emit_expr(st.value)};")
            elif isinstance(st, AugAssignStmt):
                lv = self._emit_lv(st.target)
                rhs = self._emit_expr(st.value)
                out.append(f"{pad}{lv} {st.op.value}= {rhs};")
            elif isinstance(st, IfStmt):
                out.append(f"{pad}if ({self._emit_expr_noparens(st.cond)}) {{")
                out.extend(self._emit_stmts(st.then_body, indent + 1, is_main))
                else_body = st.else_body
                while len(else_body) == 1 and isinstance(else_body[0], IfStmt):
                    elif_st = else_body[0]
                    out.append(f"{pad}}} else if ({self._emit_expr_noparens(elif_st.cond)}) {{")
                    out.extend(self._emit_stmts(elif_st.then_body, indent + 1, is_main))
                    else_body = elif_st.else_body
                if else_body:
                    out.append(f"{pad}}} else {{")
                    out.extend(self._emit_stmts(else_body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, WhileStmt):
                out.append(f"{pad}while ({self._emit_expr_noparens(st.cond)}) {{")
                out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, ForRangeStmt):
                v = _cpp_id(st.var)
                s = self._emit_expr(st.start)
                e = self._emit_expr(st.end)
                cmp_op = "<=" if st.inclusive else "<"
                if st.step is None:
                    out.append(f"{pad}for (int64_t {v} = {s}; {v} {cmp_op} {e}; {v}++) {{")
                else:
                    step_tmp = self._fresh_tmp()
                    end_tmp = self._fresh_tmp()
                    cmp_neg = ">=" if st.inclusive else ">"
                    out.append(
                        f"{pad}for (int64_t {v} = {s}, {end_tmp} = {e}, {step_tmp} = {self._emit_expr(st.step)}; "
                        f"({step_tmp} >= 0) ? ({v} {cmp_op} {end_tmp}) : ({v} {cmp_neg} {end_tmp}); "
                        f"{v} += {step_tmp}) {{"
                    )
                out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                out.append(f"{pad}}}")
            elif isinstance(st, ForEachStmt):
                it = self._emit_expr(st.iterable)
                if isinstance(st.iterable.ty, MapType):
                    if st.key_var is not None:
                        kv_tmp = self._fresh_tmp()
                        out.append(f"{pad}for (const auto& {kv_tmp} : {it}) {{")
                        out.append(f"{pad}    auto {_cpp_id(st.key_var)} = {kv_tmp}.first;")
                        out.append(f"{pad}    auto {_cpp_id(st.var)} = {kv_tmp}.second;")
                        out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                        out.append(f"{pad}}}")
                    else:
                        kv_tmp = self._fresh_tmp()
                        out.append(f"{pad}for (const auto& {kv_tmp} : {it}) {{")
                        out.append(f"{pad}    auto {_cpp_id(st.var)} = {kv_tmp}.first;")
                        out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                        out.append(f"{pad}}}")
                else:
                    out.append(f"{pad}for (const auto& {_cpp_id(st.var)} : {it}) {{")
                    out.extend(self._emit_stmts(st.body, indent + 1, is_main))
                    out.append(f"{pad}}}")
            elif isinstance(st, BreakStmt):
                out.append(f"{pad}break;")
            elif isinstance(st, ContinueStmt):
                out.append(f"{pad}continue;")
            elif isinstance(st, ReturnStmt):
                if is_main:
                    out.append(f"{pad}return 0;")
                elif st.value is None:
                    out.append(f"{pad}return;")
                else:
                    out.append(f"{pad}return {self._emit_expr(st.value)};")
            elif isinstance(st, ExprStmt):
                out.append(f"{pad}{self._emit_expr(st.expr)};")
            elif isinstance(st, PrintStmt):
                if not st.args:
                    out.append(f'{pad}std::cout << "\\n";')
                else:
                    parts = ' << " " << '.join(f"_pg_fmt({self._emit_expr(a)})" for a in st.args)
                    out.append(f'{pad}std::cout << {parts} << "\\n";')
        return out

    def _emit_lv(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            return _cpp_id(lv.name)
        if isinstance(lv, FieldLValue):
            return f"{self._emit_lv(lv.target)}.{_cpp_id(lv.field_name)}"
        if isinstance(lv, IndexLValue):
            if isinstance(lv.target.ty, MapType):
                return f"{self._emit_lv(lv.target)}[{self._emit_expr(lv.index)}]"
            return f"{self._emit_lv(lv.target)}[static_cast<size_t>({self._emit_expr(lv.index)})]"
        raise AssertionError(f"Unknown LValue: {lv}")

    def _emit_expr_noparens(self, expr: Expr) -> str:
        s = self._emit_expr(expr)
        if isinstance(expr, (BinOp, UnaryOp)) and s.startswith("(") and s.endswith(")"):
            return s[1:-1]
        return s

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            if expr.value < -9223372036854775807:
                return "INT64_MIN"
            return f"int64_t({expr.value})"
        if isinstance(expr, FloatLit):
            return format_float_literal(expr.value)
        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLit):
            return f"std::string({escape_string_literal(expr.value, style='c')})"
        if isinstance(expr, VarExpr):
            return _cpp_id(expr.name)
        if isinstance(expr, ListLit):
            elems = ", ".join(self._emit_expr(e) for e in expr.elems)
            if expr.ty is not None:
                return f"{_cpp_type(expr.ty)}{{{elems}}}"
            return f"{{{elems}}}"
        if isinstance(expr, MapLit):
            entries = ", ".join(f"{{{self._emit_expr(k)}, {self._emit_expr(v)}}}" for k, v in expr.entries)
            if expr.ty is not None:
                return f"{_cpp_type(expr.ty)}{{{entries}}}"
            return f"{{{entries}}}"
        if isinstance(expr, StructLit):
            fields = ", ".join(self._emit_expr(v) for _, v in expr.fields)
            return f"{_cpp_id(expr.struct_name)}{{{fields}}}"
        if isinstance(expr, FieldAccess):
            return f"{self._emit_expr(expr.obj)}.{_cpp_id(expr.field_name)}"
        if isinstance(expr, IndexAccess):
            if isinstance(expr.obj.ty, MapType):
                return f"{self._emit_expr(expr.obj)}.at({self._emit_expr(expr.index)})"
            return f"{self._emit_expr(expr.obj)}[static_cast<size_t>({self._emit_expr(expr.index)})]"
        if isinstance(expr, UnaryOp):
            if expr.op == UnaryOpKind.NOT:
                return f"(!{self._emit_expr(expr.operand)})"
            return f"(-{self._emit_expr(expr.operand)})"
        if isinstance(expr, BinOp):
            l = self._emit_expr(expr.left)
            r = self._emit_expr(expr.right)
            if expr.op == BinOpKind.IDIV:
                return f"({l} / {r})"
            if expr.op == BinOpKind.FLOOR_DIV:
                return f"_pg_fdiv({l}, {r})"
            if expr.op == BinOpKind.FDIV:
                return f"({l} / {r})"
            return f"({l} {expr.op.value} {r})"
        if isinstance(expr, CallExpr):
            args = ", ".join(self._emit_expr(a) for a in expr.args)
            return f"{_cpp_id(expr.func)}({args})"
        if isinstance(expr, BuiltinExpr):
            return self._emit_builtin(expr)
        raise AssertionError(f"Unknown expr: {expr}")

    def _emit_builtin(self, expr: BuiltinExpr) -> str:
        op = expr.op
        args = expr.args
        a = [self._emit_expr(x) for x in args]
        if op == BuiltinKind.LIST_PUSH:
            return f"{a[0]}.push_back({a[1]})"
        if op == BuiltinKind.LIST_POP:
            return f"_pg_pop({a[0]})"
        if op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN):
            return f"static_cast<int64_t>({a[0]}.size())"
        if op == BuiltinKind.LIST_CONTAINS:
            return f"(std::find({a[0]}.begin(), {a[0]}.end(), {a[1]}) != {a[0]}.end())"
        if op == BuiltinKind.LIST_SLICE:
            return f"_pg_slice({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.MAP_HAS:
            return f"({a[0]}.find({a[1]}) != {a[0]}.end())"
        if op == BuiltinKind.MAP_REMOVE:
            return f"(void){a[0]}.erase({a[1]})"
        if op == BuiltinKind.MAP_KEYS:
            return f"_pg_map_keys({a[0]})"
        if op == BuiltinKind.MAP_GET_OR:
            return f"_pg_map_get_or({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.STR_SUBSTR:
            return f"_pg_substr({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CONTAINS:
            return f"({a[0]}.find({a[1]}) != std::string::npos)"
        if op == BuiltinKind.STR_UPPER:
            return f"_pg_upper({a[0]})"
        if op == BuiltinKind.STR_LOWER:
            return f"_pg_lower({a[0]})"
        if op == BuiltinKind.STR_TRIM:
            return f"_pg_trim({a[0]})"
        if op == BuiltinKind.STR_SPLIT:
            return f"_pg_split({a[0]}, {a[1]})"
        if op == BuiltinKind.STR_JOIN:
            return f"_pg_join({a[0]}, {a[1]})"
        if op == BuiltinKind.STR_REPLACE:
            return f"_pg_replace({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CHAR_AT:
            return f"_pg_char_at({a[0]}, {a[1]})"
        if op == BuiltinKind.ABS:
            if expr.ty == FLOAT_TYPE:
                return f"std::fabs({a[0]})"
            return f"std::abs({a[0]})"
        if op == BuiltinKind.MIN:
            return f"std::min({a[0]}, {a[1]})"
        if op == BuiltinKind.MAX:
            return f"std::max({a[0]}, {a[1]})"
        if op == BuiltinKind.SQRT:
            return f"std::sqrt({a[0]})"
        if op == BuiltinKind.FLOOR:
            return f"static_cast<int64_t>(std::floor({a[0]}))"
        if op == BuiltinKind.CEIL:
            return f"static_cast<int64_t>(std::ceil({a[0]}))"
        if op == BuiltinKind.TO_INT:
            if args[0].ty == STR_TYPE:
                return f"static_cast<int64_t>(std::stoll({a[0]}))"
            return f"static_cast<int64_t>({a[0]})"
        if op == BuiltinKind.TO_FLOAT:
            if args[0].ty == STR_TYPE:
                return f"std::stod({a[0]})"
            return f"static_cast<double>({a[0]})"
        if op == BuiltinKind.TO_STR:
            return f"_pg_fmt({a[0]})"
        raise AssertionError(f"Unhandled builtin: {op}")
