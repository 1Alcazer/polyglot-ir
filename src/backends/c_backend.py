"""C11 code generation backend (strict -Wall -Wextra -Werror clean, zero leaks)."""

from __future__ import annotations

from backends.common import (
    C_KEYWORDS,
    collect_all_types,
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


def _c_id(name: str) -> str:
    return safe_ident(name, C_KEYWORDS)


def _mangle_type(ty: IRType) -> str:
    if isinstance(ty, PrimType):
        return ty.kind.value
    if isinstance(ty, ListType):
        return f"Vec_{_mangle_type(ty.elem)}"
    if isinstance(ty, MapType):
        return f"Map_{_mangle_type(ty.key)}_{_mangle_type(ty.val)}"
    if isinstance(ty, StructType):
        return _c_id(ty.name)
    raise AssertionError(f"Unknown type: {ty}")


def _c_type(ty: IRType) -> str:
    if isinstance(ty, PrimType):
        return {
            PrimKind.INT: "int64_t",
            PrimKind.FLOAT: "double",
            PrimKind.BOOL: "bool",
            PrimKind.STR: "pg_str",
            PrimKind.VOID: "void",
        }[ty.kind]
    return _mangle_type(ty)


def _is_c_ptr_in_param(ty: IRType) -> bool:
    return isinstance(ty, (ListType, MapType, StructType))


class CBackend:
    """Emits clean C11 code compatible with -std=c11 -Wall -Wextra -Werror."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.funcs = {f.name: f for f in program.functions}
        self.structs_map = {s.name: s for s in program.structs}
        self.used_builtins = collect_used_builtins(program.functions)
        self.used_binops = collect_used_binops(program.functions)
        self.all_types = self._expand_types(collect_all_types(program.structs, program.functions))
        self.tmp_counter = 0
        self.ptr_params: set[str] = set()  # IN ptr params (const T*) or INOUT params (T*)
        self.reassigned_params: set[str] = set()

    def _expand_types(self, base: list[IRType]) -> list[IRType]:
        out: list[IRType] = []

        def add(t: IRType) -> None:
            if t in out:
                return
            if isinstance(t, ListType):
                add(t.elem)
            elif isinstance(t, MapType):
                add(t.key)
                add(t.val)
                add(ListType(t.key))
            elif isinstance(t, StructType):
                sdef = self.structs_map[t.name]
                for f in sdef.fields:
                    add(f.ty)
            if t not in out:
                out.append(t)

        for t in base:
            add(t)
        return out

    def _fresh_tmp(self) -> str:
        name = f"__pg_t{self.tmp_counter}"
        self.tmp_counter += 1
        return name

    def emit(self) -> str:
        lines: list[str] = [
            "#include <ctype.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <string.h>",
            "",
            "typedef const char* pg_str;",
            "",
            "#if defined(__GNUC__) || defined(__clang__)",
            "#define PG_FN static inline __attribute__((unused))",
            "#else",
            "#define PG_FN static inline",
            "#endif",
            "",
            "static void** _pg_ptrs = NULL;",
            "static size_t _pg_ptrs_len = 0;",
            "static size_t _pg_ptrs_cap = 0;",
            "",
            "PG_FN void* _pg_track(void* p) {",
            "    if (!p) return NULL;",
            "    if (_pg_ptrs_len == _pg_ptrs_cap) {",
            "        _pg_ptrs_cap = _pg_ptrs_cap ? _pg_ptrs_cap * 2 : 64;",
            "        _pg_ptrs = (void**)realloc(_pg_ptrs, _pg_ptrs_cap * sizeof(void*));",
            "    }",
            "    _pg_ptrs[_pg_ptrs_len++] = p;",
            "    return p;",
            "}",
            "",
            "PG_FN void* _pg_malloc(size_t sz) {",
            "    return _pg_track(calloc(1, sz ? sz : 1));",
            "}",
            "",
            "PG_FN void* _pg_realloc(void* old_p, size_t new_sz) {",
            "    if (!old_p) return _pg_malloc(new_sz);",
            "    void* np = realloc(old_p, new_sz ? new_sz : 1);",
            "    for (size_t i = 0; i < _pg_ptrs_len; i++) {",
            "        if (_pg_ptrs[i] == old_p) { _pg_ptrs[i] = np; return np; }",
            "    }",
            "    return _pg_track(np);",
            "}",
            "",
            "PG_FN void _pg_cleanup(void) {",
            "    for (size_t i = 0; i < _pg_ptrs_len; i++) free(_pg_ptrs[i]);",
            "    free(_pg_ptrs);",
            "    _pg_ptrs = NULL;",
            "    _pg_ptrs_len = 0;",
            "    _pg_ptrs_cap = 0;",
            "}",
            "",
            "PG_FN int64_t _pg_fdiv(int64_t a, int64_t b) {",
            "    int64_t d = a / b;",
            "    int64_t r = a % b;",
            "    return (r != 0 && ((r < 0) != (b < 0))) ? (d - 1) : d;",
            "}",
            "",
            "PG_FN pg_str _pg_str_dup_n(const char* s, size_t n) {",
            "    char* buf = (char*)_pg_malloc(n + 1);",
            "    if (n > 0) memcpy(buf, s, n);",
            "    buf[n] = '\\0';",
            "    return buf;",
            "}",
            "",
            "PG_FN pg_str _pg_str_cat(pg_str a, pg_str b) {",
            "    size_t la = strlen(a), lb = strlen(b);",
            "    char* buf = (char*)_pg_malloc(la + lb + 1);",
            "    memcpy(buf, a, la);",
            "    memcpy(buf + la, b, lb);",
            "    buf[la + lb] = '\\0';",
            "    return buf;",
            "}",
            "",
            "PG_FN bool _pg_str_eq(pg_str a, pg_str b) { return strcmp(a, b) == 0; }",
            "PG_FN int _pg_str_cmp(pg_str a, pg_str b) { return strcmp(a, b); }",
            "PG_FN pg_str _pg_str_substr(pg_str s, int64_t a, int64_t b) {",
            "    int64_t n = (int64_t)strlen(s);",
            "    int64_t lo = a < 0 ? 0 : (a > n ? n : a);",
            "    int64_t hi = b < lo ? lo : (b > n ? n : b);",
            "    return _pg_str_dup_n(s + lo, (size_t)(hi - lo));",
            "}",
            "PG_FN pg_str _pg_str_upper(pg_str s) {",
            "    size_t n = strlen(s);",
            "    char* buf = (char*)_pg_malloc(n + 1);",
            "    for (size_t i = 0; i < n; i++) buf[i] = (char)toupper((unsigned char)s[i]);",
            "    buf[n] = '\\0';",
            "    return buf;",
            "}",
            "PG_FN pg_str _pg_str_lower(pg_str s) {",
            "    size_t n = strlen(s);",
            "    char* buf = (char*)_pg_malloc(n + 1);",
            "    for (size_t i = 0; i < n; i++) buf[i] = (char)tolower((unsigned char)s[i]);",
            "    buf[n] = '\\0';",
            "    return buf;",
            "}",
            "PG_FN pg_str _pg_str_trim(pg_str s) {",
            "    size_t n = strlen(s), a = 0, b = n;",
            "    while (a < b && isspace((unsigned char)s[a])) a++;",
            "    while (b > a && isspace((unsigned char)s[b - 1])) b--;",
            "    return _pg_str_dup_n(s + a, b - a);",
            "}",
            "PG_FN pg_str _pg_str_replace(pg_str s, pg_str old_s, pg_str new_s) {",
            "    size_t lo = strlen(old_s), ln = strlen(new_s);",
            "    if (lo == 0) return s;",
            "    size_t count = 0;",
            "    const char* p = s;",
            "    while ((p = strstr(p, old_s)) != NULL) { count++; p += lo; }",
            "    size_t ls = strlen(s);",
            "    char* out = (char*)_pg_malloc(ls + count * (ln > lo ? ln - lo : 0) + 1);",
            "    char* dst = out;",
            "    p = s;",
            "    const char* hit;",
            "    while ((hit = strstr(p, old_s)) != NULL) {",
            "        size_t chunk = (size_t)(hit - p);",
            "        memcpy(dst, p, chunk); dst += chunk;",
            "        memcpy(dst, new_s, ln); dst += ln;",
            "        p = hit + lo;",
            "    }",
            "    strcpy(dst, p);",
            "    return out;",
            "}",
            "PG_FN pg_str _pg_str_char_at(pg_str s, int64_t idx) {",
            "    int64_t n = (int64_t)strlen(s);",
            "    if (idx < 0 || idx >= n) return \"\";",
            "    return _pg_str_dup_n(s + idx, 1);",
            "}",
            "PG_FN pg_str _pg_fmt_int(int64_t v) {",
            "    char buf[32]; snprintf(buf, sizeof(buf), \"%lld\", (long long)v);",
            "    return _pg_str_dup_n(buf, strlen(buf));",
            "}",
            "PG_FN pg_str _pg_fmt_float(double v) {",
            "    double z = (v == 0.0) ? 0.0 : v;",
            "    char buf[64]; snprintf(buf, sizeof(buf), \"%.12g\", z);",
            "    return _pg_str_dup_n(buf, strlen(buf));",
            "}",
            "PG_FN pg_str _pg_fmt_bool(bool v) { return v ? \"true\" : \"false\"; }",
            "PG_FN pg_str _pg_fmt_str(pg_str v) { return v; }",
            "PG_FN int64_t _pg_min_int(int64_t a, int64_t b) { return a < b ? a : b; }",
            "PG_FN int64_t _pg_max_int(int64_t a, int64_t b) { return a > b ? a : b; }",
            "PG_FN double _pg_min_float(double a, double b) { return a < b ? a : b; }",
            "PG_FN double _pg_max_float(double a, double b) { return a > b ? a : b; }",
            "PG_FN int64_t _pg_abs_int(int64_t a) { return a < 0 ? -a : a; }",
            "",
        ]

        # Emit struct typedefs first, then container typedefs & helpers in dependency order
        for s in self.program.structs:
            lines.append(f"typedef struct {_c_id(s.name)} {_c_id(s.name)};")
        if self.program.structs:
            lines.append("")

        # Generate container structs & helpers in topological order
        for ty in self.all_types:
            if isinstance(ty, StructType):
                lines.extend(self._emit_struct_def(self.structs_map[ty.name]))
                lines.append("")
            elif isinstance(ty, ListType):
                lines.extend(self._emit_vec_helpers(ty))
                lines.append("")
            elif isinstance(ty, MapType):
                lines.extend(self._emit_map_helpers(ty))
                lines.append("")

        # Extra string split/join if Vec_str exists
        if ListType(STR_TYPE) in self.all_types:
            lines.extend([
                "PG_FN Vec_str _pg_str_split(pg_str s, pg_str sep) {",
                "    Vec_str out = Vec_str_new();",
                "    size_t lsep = strlen(sep);",
                "    if (lsep == 0) {",
                "        size_t n = strlen(s);",
                "        for (size_t i = 0; i < n; i++) Vec_str_push(&out, _pg_str_dup_n(s + i, 1));",
                "        return out;",
                "    }",
                "    const char* p = s;",
                "    const char* hit;",
                "    while ((hit = strstr(p, sep)) != NULL) {",
                "        Vec_str_push(&out, _pg_str_dup_n(p, (size_t)(hit - p)));",
                "        p = hit + lsep;",
                "    }",
                "    Vec_str_push(&out, _pg_str_dup_n(p, strlen(p)));",
                "    return out;",
                "}",
                "PG_FN pg_str _pg_str_join(const Vec_str* parts, pg_str sep) {",
                "    if (parts->len == 0) return \"\";",
                "    size_t lsep = strlen(sep);",
                "    size_t total = (size_t)(parts->len - 1) * lsep;",
                "    for (int64_t i = 0; i < parts->len; i++) total += strlen(parts->data[i]);",
                "    char* buf = (char*)_pg_malloc(total + 1);",
                "    char* dst = buf;",
                "    for (int64_t i = 0; i < parts->len; i++) {",
                "        if (i > 0) { memcpy(dst, sep, lsep); dst += lsep; }",
                "        size_t li = strlen(parts->data[i]);",
                "        memcpy(dst, parts->data[i], li);",
                "        dst += li;",
                "    }",
                "    *dst = '\\0';",
                "    return buf;",
                "}",
                "",
            ])

        # Forward declarations
        for fn in self.program.functions:
            if fn.name != "main":
                lines.append(self._func_sig(fn) + ";")
        if len(self.program.functions) > 1:
            lines.append("")

        for fn in self.program.functions:
            lines.extend(self._emit_func(fn))
            lines.append("")

        return "\n".join(lines)

    def _eq_expr(self, ty: IRType, a: str, b: str, is_ptr_a: bool = False, is_ptr_b: bool = False) -> str:
        if ty == STR_TYPE:
            return f"_pg_str_eq({a}, {b})"
        if isinstance(ty, PrimType):
            return f"{a} == {b}"
        pa = a if is_ptr_a else f"&({a})"
        pb = b if is_ptr_b else f"&({b})"
        return f"{_mangle_type(ty)}_eq({pa}, {pb})"

    def _ne_expr(self, ty: IRType, a: str, b: str, is_ptr_a: bool = False, is_ptr_b: bool = False) -> str:
        if ty == STR_TYPE:
            return f"!_pg_str_eq({a}, {b})"
        if isinstance(ty, PrimType):
            return f"{a} != {b}"
        pa = a if is_ptr_a else f"&({a})"
        pb = b if is_ptr_b else f"&({b})"
        return f"!{_mangle_type(ty)}_eq({pa}, {pb})"

    def _cmp_expr(self, ty: IRType, a: str, b: str) -> str:
        if ty == STR_TYPE:
            return f"_pg_str_cmp({a}, {b})"
        if ty == BOOL_TYPE:
            return f"((int)({a}) - (int)({b}))"
        return f"(({a} < {b}) ? -1 : ({a} > {b} ? 1 : 0))"

    def _clone_expr_c(self, ty: IRType, a: str, is_ptr: bool = False) -> str:
        if isinstance(ty, PrimType):
            return a
        pa = a if is_ptr else f"&({a})"
        return f"{_mangle_type(ty)}_clone({pa})"

    def _fmt_call(self, ty: IRType, a: str, is_ptr: bool = False) -> str:
        if isinstance(ty, PrimType):
            fn = {
                PrimKind.INT: "_pg_fmt_int",
                PrimKind.FLOAT: "_pg_fmt_float",
                PrimKind.BOOL: "_pg_fmt_bool",
                PrimKind.STR: "_pg_fmt_str",
            }[ty.kind]
            return f"{fn}({a})"
        pa = a if is_ptr else f"&({a})"
        return f"{_mangle_type(ty)}_fmt({pa})"

    def _emit_struct_def(self, s: StructDef) -> list[str]:
        sname = _c_id(s.name)
        out = [f"struct {sname} {{"]
        if not s.fields:
            out.append("    int _dummy;")
        else:
            for f in s.fields:
                out.append(f"    {_c_type(f.ty)} {_c_id(f.name)};")
        out.append("};")

        # clone
        out.append(f"PG_FN {sname} {sname}_clone(const {sname}* s) {{")
        if not s.fields:
            out.append(f"    return *s;")
        else:
            inits = ", ".join(
                f".{_c_id(f.name)} = {self._clone_expr_c(f.ty, f's->{_c_id(f.name)}')}"
                for f in s.fields
            )
            out.append(f"    return ({sname}){{ {inits} }};")
        out.append("}")

        # eq
        out.append(f"PG_FN bool {sname}_eq(const {sname}* a, const {sname}* b) {{")
        if not s.fields:
            out.append("    (void)a; (void)b; return true;")
        else:
            cond = " && ".join(
                self._eq_expr(f.ty, f"a->{_c_id(f.name)}", f"b->{_c_id(f.name)}")
                for f in s.fields
            )
            out.append(f"    return {cond};")
        out.append("}")

        # fmt
        out.append(f"PG_FN pg_str {sname}_fmt(const {sname}* s) {{")
        if not s.fields:
            out.append(f'    (void)s; return "{sname} {{  }}";')
        else:
            out.append(f'    pg_str res = "{sname} {{ ";')
            for idx, f in enumerate(s.fields):
                if idx > 0:
                    out.append('    res = _pg_str_cat(res, ", ");')
                out.append(f'    res = _pg_str_cat(res, "{f.name}: ");')
                out.append(f'    res = _pg_str_cat(res, {self._fmt_call(f.ty, f"s->{_c_id(f.name)}")});')
            out.append('    res = _pg_str_cat(res, " }");')
            out.append("    return res;")
        out.append("}")
        return out

    def _emit_vec_helpers(self, ty: ListType) -> list[str]:
        vname = _mangle_type(ty)
        et = _c_type(ty.elem)
        out = [
            f"typedef struct {{ {et}* data; int64_t len; int64_t cap; }} {vname};",
            f"PG_FN {vname} {vname}_new(void) {{ return ({vname}){{ NULL, 0, 0 }}; }}",
            f"PG_FN void {vname}_push({vname}* v, {et} val) {{",
            f"    if (v->len == v->cap) {{",
            f"        v->cap = v->cap ? v->cap * 2 : 8;",
            f"        v->data = ({et}*)_pg_realloc(v->data, (size_t)v->cap * sizeof({et}));",
            f"    }}",
            f"    v->data[v->len++] = val;",
            f"}}",
            f"PG_FN {vname} {vname}_from(const {et}* items, int64_t n) {{",
            f"    {vname} v = {vname}_new();",
            f"    if (n > 0) {{",
            f"        v.cap = n; v.len = n;",
            f"        v.data = ({et}*)_pg_malloc((size_t)n * sizeof({et}));",
            f"        for (int64_t i = 0; i < n; i++) v.data[i] = {self._clone_expr_c(ty.elem, 'items[i]')};",
            f"    }}",
            f"    return v;",
            f"}}",
            f"PG_FN {et} {vname}_pop({vname}* v) {{ return v->data[--v->len]; }}",
            f"PG_FN {vname} {vname}_clone(const {vname}* v) {{ return {vname}_from(v->data, v->len); }}",
            f"PG_FN bool {vname}_eq(const {vname}* a, const {vname}* b) {{",
            f"    if (a->len != b->len) return false;",
            f"    for (int64_t i = 0; i < a->len; i++) if ({self._ne_expr(ty.elem, 'a->data[i]', 'b->data[i]')}) return false;",
            f"    return true;",
            f"}}",
            f"PG_FN bool {vname}_contains(const {vname}* v, {et} val) {{",
            f"    for (int64_t i = 0; i < v->len; i++) if ({self._eq_expr(ty.elem, 'v->data[i]', 'val')}) return true;",
            f"    return false;",
            f"}}",
            f"PG_FN {vname} {vname}_slice(const {vname}* v, int64_t a, int64_t b) {{",
            f"    int64_t lo = a < 0 ? 0 : (a > v->len ? v->len : a);",
            f"    int64_t hi = b < lo ? lo : (b > v->len ? v->len : b);",
            f"    return {vname}_from(v->data + lo, hi - lo);",
            f"}}",
            f"PG_FN pg_str {vname}_fmt(const {vname}* v) {{",
            f'    pg_str res = "[";',
            f"    for (int64_t i = 0; i < v->len; i++) {{",
            f'        if (i > 0) res = _pg_str_cat(res, ", ");',
            f"        res = _pg_str_cat(res, {self._fmt_call(ty.elem, 'v->data[i]')});",
            f"    }}",
            f'    return _pg_str_cat(res, "]");',
            f"}}",
        ]
        return out

    def _emit_map_helpers(self, ty: MapType) -> list[str]:
        mname = _mangle_type(ty)
        kt = _c_type(ty.key)
        vt = _c_type(ty.val)
        vkname = _mangle_type(ListType(ty.key))
        out = [
            f"typedef struct {{ {kt}* keys; {vt}* vals; int64_t len; int64_t cap; }} {mname};",
            f"PG_FN {mname} {mname}_new(void) {{ return ({mname}){{ NULL, NULL, 0, 0 }}; }}",
            f"PG_FN int64_t {mname}_find(const {mname}* m, {kt} k) {{",
            f"    int64_t lo = 0, hi = m->len - 1;",
            f"    while (lo <= hi) {{",
            f"        int64_t mid = lo + (hi - lo) / 2;",
            f"        int c = {self._cmp_expr(ty.key, 'm->keys[mid]', 'k')};",
            f"        if (c == 0) return mid;",
            f"        if (c < 0) lo = mid + 1; else hi = mid - 1;",
            f"    }}",
            f"    return -1;",
            f"}}",
            f"PG_FN void {mname}_set({mname}* m, {kt} k, {vt} v) {{",
            f"    int64_t lo = 0, hi = m->len;",
            f"    while (lo < hi) {{",
            f"        int64_t mid = lo + (hi - lo) / 2;",
            f"        int c = {self._cmp_expr(ty.key, 'm->keys[mid]', 'k')};",
            f"        if (c == 0) {{ m->vals[mid] = v; return; }}",
            f"        if (c < 0) lo = mid + 1; else hi = mid;",
            f"    }}",
            f"    if (m->len == m->cap) {{",
            f"        m->cap = m->cap ? m->cap * 2 : 8;",
            f"        m->keys = ({kt}*)_pg_realloc(m->keys, (size_t)m->cap * sizeof({kt}));",
            f"        m->vals = ({vt}*)_pg_realloc(m->vals, (size_t)m->cap * sizeof({vt}));",
            f"    }}",
            f"    for (int64_t i = m->len; i > lo; i--) {{",
            f"        m->keys[i] = m->keys[i - 1]; m->vals[i] = m->vals[i - 1];",
            f"    }}",
            f"    m->keys[lo] = k; m->vals[lo] = v; m->len++;",
            f"}}",
            f"PG_FN {mname} {mname}_from(const {kt}* ks, const {vt}* vs, int64_t n) {{",
            f"    {mname} m = {mname}_new();",
            f"    for (int64_t i = 0; i < n; i++) {mname}_set(&m, ks[i], {self._clone_expr_c(ty.val, 'vs[i]')});",
            f"    return m;",
            f"}}",
            f"PG_FN bool {mname}_has(const {mname}* m, {kt} k) {{ return {mname}_find(m, k) >= 0; }}",
            f"PG_FN {vt} {mname}_get(const {mname}* m, {kt} k) {{",
            f"    int64_t idx = {mname}_find(m, k);",
            f"    return {self._clone_expr_c(ty.val, 'm->vals[idx]')};",
            f"}}",
            f"PG_FN {vt}* {mname}_get_mut({mname}* m, {kt} k) {{",
            f"    int64_t idx = {mname}_find(m, k);",
            f"    return &m->vals[idx];",
            f"}}",
            f"PG_FN {vt} {mname}_get_or(const {mname}* m, {kt} k, {vt} def) {{",
            f"    int64_t idx = {mname}_find(m, k);",
            f"    return idx >= 0 ? {self._clone_expr_c(ty.val, 'm->vals[idx]')} : def;",
            f"}}",
            f"PG_FN void {mname}_remove({mname}* m, {kt} k) {{",
            f"    int64_t idx = {mname}_find(m, k);",
            f"    if (idx < 0) return;",
            f"    for (int64_t i = idx; i + 1 < m->len; i++) {{",
            f"        m->keys[i] = m->keys[i + 1]; m->vals[i] = m->vals[i + 1];",
            f"    }}",
            f"    m->len--;",
            f"}}",
            f"PG_FN {vkname} {mname}_keys(const {mname}* m) {{ return {vkname}_from(m->keys, m->len); }}",
            f"PG_FN {mname} {mname}_clone(const {mname}* m) {{",
            f"    {mname} out = {mname}_new();",
            f"    if (m->len > 0) {{",
            f"        out.cap = m->len; out.len = m->len;",
            f"        out.keys = ({kt}*)_pg_malloc((size_t)m->len * sizeof({kt}));",
            f"        out.vals = ({vt}*)_pg_malloc((size_t)m->len * sizeof({vt}));",
            f"        for (int64_t i = 0; i < m->len; i++) {{",
            f"            out.keys[i] = m->keys[i];",
            f"            out.vals[i] = {self._clone_expr_c(ty.val, 'm->vals[i]')};",
            f"        }}",
            f"    }}",
            f"    return out;",
            f"}}",
            f"PG_FN bool {mname}_eq(const {mname}* a, const {mname}* b) {{",
            f"    if (a->len != b->len) return false;",
            f"    for (int64_t i = 0; i < a->len; i++) {{",
            f"        if ({self._ne_expr(ty.key, 'a->keys[i]', 'b->keys[i]')}) return false;",
            f"        if ({self._ne_expr(ty.val, 'a->vals[i]', 'b->vals[i]')}) return false;",
            f"    }}",
            f"    return true;",
            f"}}",
            f"PG_FN pg_str {mname}_fmt(const {mname}* m) {{",
            f'    pg_str res = "{{";',
            f"    for (int64_t i = 0; i < m->len; i++) {{",
            f'        if (i > 0) res = _pg_str_cat(res, ", ");',
            f"        res = _pg_str_cat(res, {self._fmt_call(ty.key, 'm->keys[i]')});",
            f'        res = _pg_str_cat(res, ": ");',
            f"        res = _pg_str_cat(res, {self._fmt_call(ty.val, 'm->vals[i]')});",
            f"    }}",
            f'    return _pg_str_cat(res, "}}");',
            f"}}",
        ]
        return out

    def _func_sig(self, fn: FuncDef) -> str:
        reassigned = collect_reassigned_vars(fn.body)
        if fn.name == "main":
            return "int main(void)"
        params: list[str] = []
        for p in fn.params:
            pname = _c_id(p.name)
            cty = _c_type(p.ty)
            if p.mode == ParamMode.INOUT:
                params.append(f"{cty}* {pname}")
            elif _is_c_ptr_in_param(p.ty) and p.name not in reassigned:
                params.append(f"const {cty}* {pname}")
            else:
                params.append(f"{cty} {pname}")
        pstr = ", ".join(params) if params else "void"
        return f"{_c_type(fn.return_type)} {_c_id(fn.name)}({pstr})"

    def _emit_func(self, fn: FuncDef) -> list[str]:
        self.tmp_counter = 0
        self.reassigned_params = collect_reassigned_vars(fn.body)
        self.ptr_params = {
            p.name
            for p in fn.params
            if p.mode == ParamMode.INOUT or (_is_c_ptr_in_param(p.ty) and p.name not in self.reassigned_params)
        }
        out = [self._func_sig(fn) + " {"]
        for p in fn.params:
            if not self._param_mentioned(p.name, fn.body):
                out.append(f"    (void){_c_id(p.name)};")
        is_main = fn.name == "main"
        out.extend(self._emit_stmts(fn.body, 1, is_main=is_main))
        if is_main:
            out.append("    _pg_cleanup();")
            out.append("    return 0;")
        out.append("}")
        return out

    def _param_mentioned(self, name: str, stmts: list[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, VarDecl) and expr_mentions_var(st.init, name):
                return True
            if isinstance(st, (AssignStmt, AugAssignStmt)):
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
                cty = _c_type(st.ty) if st.ty else "int64_t"
                out.append(f"{pad}{cty} {_c_id(st.name)} = {self._emit_owned_expr(st.init)};")
            elif isinstance(st, AssignStmt):
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    mname = _mangle_type(st.target.target.ty)
                    mptr = self._emit_lv_ptr(st.target.target)
                    k = self._emit_expr(st.target.index)
                    v = self._emit_owned_expr(st.value)
                    out.append(f"{pad}{mname}_set({mptr}, {k}, {v});")
                else:
                    out.append(f"{pad}{self._emit_lv(st.target)} = {self._emit_owned_expr(st.value)};")
            elif isinstance(st, AugAssignStmt):
                rhs = self._emit_expr(st.value)
                if isinstance(st.target, IndexLValue) and isinstance(st.target.target.ty, MapType):
                    mname = _mangle_type(st.target.target.ty)
                    mptr = self._emit_lv_ptr(st.target.target)
                    k = self._emit_expr(st.target.index)
                    vt = _c_type(st.target.ty) if st.target.ty else "int64_t"
                    tmp = self._fresh_tmp()
                    out.append(f"{pad}{{ {vt}* {tmp} = {mname}_get_mut({mptr}, {k});")
                    if st.op == BinOpKind.FLOOR_DIV:
                        out.append(f"{pad}  *{tmp} = _pg_fdiv(*{tmp}, {rhs}); }}")
                    elif st.op == BinOpKind.ADD and st.target.ty == STR_TYPE:
                        out.append(f"{pad}  *{tmp} = _pg_str_cat(*{tmp}, {rhs}); }}")
                    else:
                        out.append(f"{pad}  *{tmp} {st.op.value}= {rhs}; }}")
                else:
                    lv = self._emit_lv(st.target)
                    if st.op == BinOpKind.FLOOR_DIV:
                        out.append(f"{pad}{lv} = _pg_fdiv({lv}, {rhs});")
                    elif st.op == BinOpKind.ADD and st.target.ty == STR_TYPE:
                        out.append(f"{pad}{lv} = _pg_str_cat({lv}, {rhs});")
                    else:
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
                v = _c_id(st.var)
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
                it_ptr = self._emit_ptr_expr(st.iterable)
                idx_tmp = self._fresh_tmp()
                iter_tmp = self._fresh_tmp()
                it_ty = st.iterable.ty
                if isinstance(it_ty, MapType):
                    mname = _mangle_type(it_ty)
                    out.append(f"{pad}{{ const {mname}* {iter_tmp} = {it_ptr};")
                    out.append(f"{pad}  for (int64_t {idx_tmp} = 0; {idx_tmp} < {iter_tmp}->len; {idx_tmp}++) {{")
                    if st.key_var is not None:
                        out.append(f"{pad}    {_c_type(it_ty.key)} {_c_id(st.key_var)} = {iter_tmp}->keys[{idx_tmp}];")
                        out.append(f"{pad}    {_c_type(it_ty.val)} {_c_id(st.var)} = {self._clone_expr_c(it_ty.val, f'{iter_tmp}->vals[{idx_tmp}]')};")
                    else:
                        out.append(f"{pad}    {_c_type(it_ty.key)} {_c_id(st.var)} = {iter_tmp}->keys[{idx_tmp}];")
                    out.extend(self._emit_stmts(st.body, indent + 2, is_main))
                    out.append(f"{pad}  }}")
                    out.append(f"{pad}}}")
                elif isinstance(it_ty, ListType):
                    vname = _mangle_type(it_ty)
                    out.append(f"{pad}{{ const {vname}* {iter_tmp} = {it_ptr};")
                    out.append(f"{pad}  for (int64_t {idx_tmp} = 0; {idx_tmp} < {iter_tmp}->len; {idx_tmp}++) {{")
                    out.append(f"{pad}    {_c_type(it_ty.elem)} {_c_id(st.var)} = {self._clone_expr_c(it_ty.elem, f'{iter_tmp}->data[{idx_tmp}]')};")
                    out.extend(self._emit_stmts(st.body, indent + 2, is_main))
                    out.append(f"{pad}  }}")
                    out.append(f"{pad}}}")
            elif isinstance(st, BreakStmt):
                out.append(f"{pad}break;")
            elif isinstance(st, ContinueStmt):
                out.append(f"{pad}continue;")
            elif isinstance(st, ReturnStmt):
                if is_main:
                    out.append(f"{pad}_pg_cleanup();")
                    out.append(f"{pad}return 0;")
                elif st.value is None:
                    out.append(f"{pad}return;")
                else:
                    out.append(f"{pad}return {self._emit_owned_expr(st.value)};")
            elif isinstance(st, ExprStmt):
                out.append(f"{pad}{self._emit_expr(st.expr)};")
            elif isinstance(st, PrintStmt):
                if not st.args:
                    out.append(f'{pad}printf("\\n");')
                else:
                    fmts = " ".join("%s" for _ in st.args)
                    args = ", ".join(self._fmt_expr(a) for a in st.args)
                    out.append(f'{pad}printf("{fmts}\\n", {args});')
        return out

    def _emit_expr_noparens(self, expr: Expr) -> str:
        s = self._emit_expr(expr)
        if isinstance(expr, (BinOp, UnaryOp)) and s.startswith("(") and s.endswith(")"):
            return s[1:-1]
        return s

    def _fmt_expr(self, expr: Expr) -> str:
        assert expr.ty is not None
        if isinstance(expr.ty, PrimType):
            return self._fmt_call(expr.ty, self._emit_expr(expr), is_ptr=False)
        return f"{_mangle_type(expr.ty)}_fmt({self._emit_ptr_expr(expr)})"

    def _emit_lv(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            name = _c_id(lv.name)
            return f"(*{name})" if lv.name in self.ptr_params else name
        if isinstance(lv, FieldLValue):
            if isinstance(lv.target, VarLValue) and lv.target.name in self.ptr_params:
                return f"{_c_id(lv.target.name)}->{_c_id(lv.field_name)}"
            return f"{self._emit_lv(lv.target)}.{_c_id(lv.field_name)}"
        if isinstance(lv, IndexLValue):
            return f"{self._emit_lv(lv.target)}.data[{self._emit_expr(lv.index)}]"
        raise AssertionError(f"Unknown LValue: {lv}")

    def _emit_lv_ptr(self, lv: LValue) -> str:
        if isinstance(lv, VarLValue):
            name = _c_id(lv.name)
            return name if lv.name in self.ptr_params else f"&{name}"
        return f"&({self._emit_lv(lv)})"

    def _emit_ptr_expr(self, expr: Expr) -> str:
        if isinstance(expr, VarExpr):
            name = _c_id(expr.name)
            return name if expr.name in self.ptr_params else f"&{name}"
        if isinstance(expr, (FieldAccess, IndexAccess)) and not (
            isinstance(expr, IndexAccess) and isinstance(expr.obj.ty, MapType)
        ):
            return f"&({self._emit_expr(expr)})"
        # Rvalue struct/list/map: 1-element C11 array compound literal is valid for all types
        assert expr.ty is not None
        return f"(&(({_c_type(expr.ty)}[1]){{ {self._emit_expr(expr)} }})[0])"

    def _emit_owned_expr(self, expr: Expr) -> str:
        raw = self._emit_expr(expr)
        if expr.ty is not None and _is_c_ptr_in_param(expr.ty):
            if isinstance(expr, VarExpr):
                if expr.name in self.ptr_params:
                    return f"{_mangle_type(expr.ty)}_clone({_c_id(expr.name)})"
                return f"{_mangle_type(expr.ty)}_clone(&{_c_id(expr.name)})"
            if isinstance(expr, FieldAccess):
                return f"{_mangle_type(expr.ty)}_clone(&({raw}))"
            if isinstance(expr, IndexAccess) and isinstance(expr.obj.ty, ListType):
                return f"{_mangle_type(expr.ty)}_clone(&({raw}))"
        return raw

    def _emit_call_arg(self, mode: ParamMode, ty: IRType, arg: Expr, is_reassigned_param: bool = False) -> str:
        if mode == ParamMode.INOUT:
            assert isinstance(arg, VarExpr)
            name = _c_id(arg.name)
            return name if arg.name in self.ptr_params else f"&{name}"
        if _is_c_ptr_in_param(ty):
            if is_reassigned_param:
                return self._emit_owned_expr(arg)
            if isinstance(arg, VarExpr):
                name = _c_id(arg.name)
                return name if arg.name in self.ptr_params else f"&{name}"
            if isinstance(arg, FieldAccess) or (isinstance(arg, IndexAccess) and isinstance(arg.obj.ty, ListType)):
                return f"&({self._emit_expr(arg)})"
            # Addressable 1-element array compound literal wrapper for rvalues
            return f"(&(({_c_type(ty)}[1]){{ {self._emit_expr(arg)} }})[0])"
        return self._emit_expr(arg)

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            if expr.value < -9223372036854775807:
                return "INT64_MIN"
            return f"INT64_C({expr.value})"
        if isinstance(expr, FloatLit):
            return format_float_literal(expr.value)
        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"
        if isinstance(expr, StrLit):
            return escape_string_literal(expr.value, style="c")
        if isinstance(expr, VarExpr):
            name = _c_id(expr.name)
            if expr.name in self.ptr_params:
                return f"(*{name})"
            return name
        if isinstance(expr, ListLit):
            assert isinstance(expr.ty, ListType)
            vname = _mangle_type(expr.ty)
            if not expr.elems:
                return f"{vname}_new()"
            et = _c_type(expr.ty.elem)
            elems = ", ".join(self._emit_expr(e) for e in expr.elems)
            return f"{vname}_from(({et}[]){{ {elems} }}, {len(expr.elems)})"
        if isinstance(expr, MapLit):
            assert isinstance(expr.ty, MapType)
            mname = _mangle_type(expr.ty)
            if not expr.entries:
                return f"{mname}_new()"
            kt = _c_type(expr.ty.key)
            vt = _c_type(expr.ty.val)
            ks = ", ".join(self._emit_expr(k) for k, _ in expr.entries)
            vs = ", ".join(self._emit_expr(v) for _, v in expr.entries)
            return f"{mname}_from(({kt}[]){{ {ks} }}, ({vt}[]){{ {vs} }}, {len(expr.entries)})"
        if isinstance(expr, StructLit):
            sname = _c_id(expr.struct_name)
            fields = ", ".join(
                f".{_c_id(k)} = {self._emit_owned_expr(v)}" for k, v in expr.fields
            )
            return f"(({sname}){{ {fields} }})"
        if isinstance(expr, FieldAccess):
            if isinstance(expr.obj, VarExpr) and expr.obj.name in self.ptr_params:
                return f"{_c_id(expr.obj.name)}->{_c_id(expr.field_name)}"
            return f"{self._emit_expr(expr.obj)}.{_c_id(expr.field_name)}"
        if isinstance(expr, IndexAccess):
            if isinstance(expr.obj.ty, MapType):
                mname = _mangle_type(expr.obj.ty)
                return f"{mname}_get({self._emit_ptr_expr(expr.obj)}, {self._emit_expr(expr.index)})"
            if isinstance(expr.obj, VarExpr) and expr.obj.name in self.ptr_params:
                return f"{_c_id(expr.obj.name)}->data[{self._emit_expr(expr.index)}]"
            return f"{self._emit_expr(expr.obj)}.data[{self._emit_expr(expr.index)}]"
        if isinstance(expr, UnaryOp):
            if expr.op == UnaryOpKind.NOT:
                return f"(!{self._emit_expr(expr.operand)})"
            return f"(-{self._emit_expr(expr.operand)})"
        if isinstance(expr, BinOp):
            l = self._emit_expr(expr.left)
            r = self._emit_expr(expr.right)
            if expr.left.ty == STR_TYPE and expr.right.ty == STR_TYPE and expr.op == BinOpKind.ADD:
                return f"_pg_str_cat({l}, {r})"
            if expr.op == BinOpKind.EQ:
                if expr.left.ty is not None and (expr.left.ty == STR_TYPE or _is_c_ptr_in_param(expr.left.ty)):
                    if expr.left.ty == STR_TYPE:
                        return f"_pg_str_eq({l}, {r})"
                    return f"{_mangle_type(expr.left.ty)}_eq({self._emit_ptr_expr(expr.left)}, {self._emit_ptr_expr(expr.right)})"
                return f"({l} == {r})"
            if expr.op == BinOpKind.NE:
                if expr.left.ty is not None and (expr.left.ty == STR_TYPE or _is_c_ptr_in_param(expr.left.ty)):
                    if expr.left.ty == STR_TYPE:
                        return f"(!_pg_str_eq({l}, {r}))"
                    return f"(!{_mangle_type(expr.left.ty)}_eq({self._emit_ptr_expr(expr.left)}, {self._emit_ptr_expr(expr.right)}))"
                return f"({l} != {r})"
            if expr.left.ty == STR_TYPE and expr.right.ty == STR_TYPE and expr.op in (
                BinOpKind.LT, BinOpKind.LE, BinOpKind.GT, BinOpKind.GE
            ):
                return f"(_pg_str_cmp({l}, {r}) {expr.op.value} 0)"
            if expr.op == BinOpKind.IDIV:
                return f"({l} / {r})"
            if expr.op == BinOpKind.FLOOR_DIV:
                return f"_pg_fdiv({l}, {r})"
            if expr.op == BinOpKind.FDIV:
                return f"({l} / {r})"
            return f"({l} {expr.op.value} {r})"
        if isinstance(expr, CallExpr):
            callee = self.funcs[expr.func]
            callee_reassigned = collect_reassigned_vars(callee.body)
            args = ", ".join(
                self._emit_call_arg(p.mode, p.ty, a, is_reassigned_param=(p.name in callee_reassigned))
                for p, a in zip(callee.params, expr.args)
            )
            return f"{_c_id(expr.func)}({args})"
        if isinstance(expr, BuiltinExpr):
            return self._emit_builtin(expr)
        raise AssertionError(f"Unknown expr: {expr}")

    def _emit_builtin(self, expr: BuiltinExpr) -> str:
        op = expr.op
        args = expr.args
        a = [self._emit_expr(x) for x in args]
        if op == BuiltinKind.LIST_PUSH:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_push({self._emit_ptr_expr(args[0])}, {self._emit_owned_expr(args[1])})"
        if op == BuiltinKind.LIST_POP:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_pop({self._emit_ptr_expr(args[0])})"
        if op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN):
            if isinstance(args[0], VarExpr) and args[0].name in self.ptr_params:
                return f"{_c_id(args[0].name)}->len"
            return f"{a[0]}.len"
        if op == BuiltinKind.STR_LEN:
            return f"((int64_t)strlen({a[0]}))"
        if op == BuiltinKind.LIST_CONTAINS:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_contains({self._emit_ptr_expr(args[0])}, {a[1]})"
        if op == BuiltinKind.LIST_SLICE:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_slice({self._emit_ptr_expr(args[0])}, {a[1]}, {a[2]})"
        if op == BuiltinKind.MAP_HAS:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_has({self._emit_ptr_expr(args[0])}, {a[1]})"
        if op == BuiltinKind.MAP_REMOVE:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_remove({self._emit_ptr_expr(args[0])}, {a[1]})"
        if op == BuiltinKind.MAP_KEYS:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_keys({self._emit_ptr_expr(args[0])})"
        if op == BuiltinKind.MAP_GET_OR:
            assert args[0].ty is not None
            return f"{_mangle_type(args[0].ty)}_get_or({self._emit_ptr_expr(args[0])}, {a[1]}, {self._emit_owned_expr(args[2])})"
        if op == BuiltinKind.STR_SUBSTR:
            return f"_pg_str_substr({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CONTAINS:
            return f"(strstr({a[0]}, {a[1]}) != NULL)"
        if op == BuiltinKind.STR_UPPER:
            return f"_pg_str_upper({a[0]})"
        if op == BuiltinKind.STR_LOWER:
            return f"_pg_str_lower({a[0]})"
        if op == BuiltinKind.STR_TRIM:
            return f"_pg_str_trim({a[0]})"
        if op == BuiltinKind.STR_SPLIT:
            return f"_pg_str_split({a[0]}, {a[1]})"
        if op == BuiltinKind.STR_JOIN:
            return f"_pg_str_join({self._emit_ptr_expr(args[0])}, {a[1]})"
        if op == BuiltinKind.STR_REPLACE:
            return f"_pg_str_replace({a[0]}, {a[1]}, {a[2]})"
        if op == BuiltinKind.STR_CHAR_AT:
            return f"_pg_str_char_at({a[0]}, {a[1]})"
        if op == BuiltinKind.ABS:
            return f"fabs({a[0]})" if expr.ty == FLOAT_TYPE else f"_pg_abs_int({a[0]})"
        if op == BuiltinKind.MIN:
            return f"_pg_min_float({a[0]}, {a[1]})" if expr.ty == FLOAT_TYPE else f"_pg_min_int({a[0]}, {a[1]})"
        if op == BuiltinKind.MAX:
            return f"_pg_max_float({a[0]}, {a[1]})" if expr.ty == FLOAT_TYPE else f"_pg_max_int({a[0]}, {a[1]})"
        if op == BuiltinKind.SQRT:
            return f"sqrt({a[0]})"
        if op == BuiltinKind.FLOOR:
            return f"((int64_t)floor({a[0]}))"
        if op == BuiltinKind.CEIL:
            return f"((int64_t)ceil({a[0]}))"
        if op == BuiltinKind.TO_INT:
            if args[0].ty == STR_TYPE:
                return f"((int64_t)strtoll({a[0]}, NULL, 10))"
            return f"((int64_t)({a[0]}))"
        if op == BuiltinKind.TO_FLOAT:
            if args[0].ty == STR_TYPE:
                return f"strtod({a[0]}, NULL)"
            return f"((double)({a[0]}))"
        if op == BuiltinKind.TO_STR:
            return self._fmt_expr(args[0])
        raise AssertionError(f"Unhandled builtin: {op}")
