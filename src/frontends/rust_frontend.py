"""Safe Rust frontend -> Universal Typed IR."""

from __future__ import annotations

from frontends.lexer import Lexer, TokenStream
from frontends.poly import PendingContains, PendingDiv, PendingLen, PendingSlice, resolve_poly_builtins
from ir.errors import ParseError, SourceSpan, UnsupportedFeatureError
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
    Param,
    ParamMode,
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


_RUST_RUNTIME_HELPERS = {"_pg_fdiv", "_pg_fmt_f64"}


class RustFrontend:
    """Recursive-descent safe Rust parser -> Polyglot-IR."""

    def __init__(self, source: str, filename: str = "<rust>") -> None:
        self.tokens = Lexer(
            source,
            filename,
            double_ops=(
                "==", "!=", "<=", ">=", "&&", "||", "->", "=>", "..=", "..", "::",
                "+=", "-=", "*=", "/=", "%=",
            ),
        ).tokenize()
        self.ts = TokenStream(self.tokens)
        self.filename = filename
        self.struct_names: set[str] = set()

    def parse(self) -> Program:
        structs: list[StructDef] = []
        functions: list[FuncDef] = []

        while not self.ts.at("EOF"):
            if self.ts.at("PUNCT", "#"):
                self._skip_attribute()
                continue
            if self.ts.at("IDENT", "use"):
                self._skip_until_semi()
                continue
            if self.ts.at("IDENT", "unsafe"):
                raise UnsupportedFeatureError("unsafe Rust is not supported", self.ts.peek().span)
            if self.ts.at("IDENT", "trait") or self.ts.at("IDENT", "impl"):
                self._skip_item_block()
                continue
            if self.ts.at("IDENT", "pub"):
                self.ts.advance()
                continue
            if self.ts.at("IDENT", "struct"):
                sdef = self._parse_struct()
                self.struct_names.add(sdef.name)
                structs.append(sdef)
                continue
            if self.ts.at("IDENT", "fn"):
                fn = self._parse_fn()
                if fn is not None:
                    functions.append(fn)
                continue
            raise UnsupportedFeatureError(
                f"Unsupported top-level Rust item '{self.ts.peek().value}'", self.ts.peek().span
            )

        return resolve_poly_builtins(Program(structs=structs, functions=functions))

    def _skip_attribute(self) -> None:
        self.ts.expect("PUNCT", "#")
        self.ts.match("OP", "!")
        self.ts.expect("PUNCT", "[")
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "PUNCT" and t.value == "[":
                depth += 1
            elif t.kind == "PUNCT" and t.value == "]":
                depth -= 1

    def _skip_until_semi(self) -> None:
        while not self.ts.at("PUNCT", ";") and not self.ts.at("EOF"):
            self.ts.advance()
        self.ts.match("PUNCT", ";")

    def _skip_item_block(self) -> None:
        while not self.ts.at("PUNCT", "{") and not self.ts.at("EOF"):
            self.ts.advance()
        self._skip_braces()

    def _skip_braces(self) -> None:
        self.ts.expect("PUNCT", "{")
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "PUNCT" and t.value == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.value == "}":
                depth -= 1

    def _parse_type(self) -> IRType:
        # Handle &T, &mut T
        if self.ts.match("OP", "&"):
            self.ts.match("IDENT", "mut")
            return self._parse_type()
        if self.ts.match("PUNCT", "("):
            self.ts.expect("PUNCT", ")")
            return VOID_TYPE
        t = self.ts.expect("IDENT")
        if t.value in ("i64", "i32", "isize", "usize"):
            return INT_TYPE
        if t.value in ("f64", "f32"):
            return FLOAT_TYPE
        if t.value == "bool":
            return BOOL_TYPE
        if t.value in ("String", "str"):
            return STR_TYPE
        if t.value == "Vec":
            self.ts.expect("OP", "<")
            el = self._parse_type()
            self.ts.expect("OP", ">")
            return ListType(el)
        if t.value == "BTreeMap":
            self.ts.expect("OP", "<")
            k = self._parse_type()
            self.ts.expect("PUNCT", ",")
            v = self._parse_type()
            self.ts.expect("OP", ">")
            return MapType(k, v)
        if t.value in self.struct_names:
            return StructType(t.value)
        raise UnsupportedFeatureError(f"Unsupported Rust type '{t.value}'", t.span)

    def _parse_struct(self) -> StructDef:
        sp = self.ts.expect("IDENT", "struct").span
        name = self.ts.expect("IDENT").value
        self.ts.expect("PUNCT", "{")
        fields: list[Param] = []
        while not self.ts.at("PUNCT", "}"):
            self.ts.match("IDENT", "pub")
            fname = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ":")
            fty = self._parse_type()
            fields.append(Param(fname, fty, span=sp))
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", "}")
        return StructDef(name, fields, span=sp)

    def _parse_fn(self) -> FuncDef | None:
        sp = self.ts.expect("IDENT", "fn").span
        name = self.ts.expect("IDENT").value
        if name in _RUST_RUNTIME_HELPERS:
            while not self.ts.at("PUNCT", "{") and not self.ts.at("EOF"):
                self.ts.advance()
            self._skip_braces()
            return None
        self.ts.expect("PUNCT", "(")
        params: list[Param] = []
        while not self.ts.at("PUNCT", ")"):
            self.ts.match("IDENT", "mut")
            pname = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ":")
            mode = ParamMode.IN
            if self.ts.match("OP", "&"):
                if self.ts.match("IDENT", "mut"):
                    mode = ParamMode.INOUT
            pty = self._parse_type()
            params.append(Param(pname, pty, mode, span=sp))
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", ")")
        ret_ty = VOID_TYPE
        if self.ts.match("OP", "->"):
            ret_ty = self._parse_type()
        body = self._parse_block()
        # Strip leading shadow-clone `let mut p: T = p.clone();` emitted by RustBackend
        pnames = {p.name for p in params}
        while (
            body
            and isinstance(body[0], VarDecl)
            and body[0].name in pnames
            and isinstance(body[0].init, VarExpr)
            and body[0].init.name == body[0].name
        ):
            body.pop(0)
        return FuncDef(name, params, ret_ty, body, span=sp)

    def _parse_block(self) -> list[Stmt]:
        self.ts.expect("PUNCT", "{")
        out: list[Stmt] = []
        while not self.ts.at("PUNCT", "}") and not self.ts.at("EOF"):
            if self.ts.at("PUNCT", ";"):
                self.ts.advance()
                continue
            out.extend(self._parse_stmt())
        self.ts.expect("PUNCT", "}")
        return out

    def _parse_stmt(self) -> list[Stmt]:
        tok = self.ts.peek()
        sp = tok.span
        if tok.kind == "PUNCT" and tok.value == "{":
            # Scoped block: check if it's RustBackend's stepped ForRangeStmt pattern:
            # { let mut v: i64 = start; let __pg_t0: i64 = end; let __pg_t1: i64 = step; while ... { ...; v += __pg_t1; } }
            stmts = self._parse_block()
            if (
                len(stmts) == 4
                and isinstance(stmts[0], VarDecl)
                and isinstance(stmts[1], VarDecl)
                and isinstance(stmts[2], VarDecl)
                and isinstance(stmts[3], WhileStmt)
                and stmts[0].name.startswith("__pg_t")
                and stmts[1].name.startswith("__pg_t")
                and stmts[2].name.startswith("__pg_t")
                and len(stmts[3].body) >= 2
                and isinstance(stmts[3].body[0], VarDecl)
                and isinstance(stmts[3].body[1], AugAssignStmt)
            ):
                var = stmts[3].body[0].name
                start = stmts[0].init
                end = stmts[1].init
                step = stmts[2].init
                w_body = stmts[3].body[2:]
                inclusive = "<=" in repr(stmts[3].cond)
                return [ForRangeStmt(var, start, end, inclusive, step, w_body, span=sp)]
            return stmts

        if tok.kind == "IDENT":
            kw = tok.value
            if kw == "unsafe":
                raise UnsupportedFeatureError("unsafe Rust is not supported", sp)
            if kw == "let":
                self.ts.advance()
                self.ts.match("IDENT", "mut")
                # Ignore `let _ = m.remove(...);`
                if self.ts.at("IDENT", "_"):
                    self.ts.advance()
                    self.ts.expect("OP", "=")
                    e = self._parse_expr()
                    self.ts.expect("PUNCT", ";")
                    return [ExprStmt(e, span=sp)]
                name = self.ts.expect("IDENT").value
                ty: IRType | None = None
                if self.ts.match("PUNCT", ":"):
                    ty = self._parse_type()
                self.ts.expect("OP", "=")
                init = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return [VarDecl(name, ty, init, span=sp)]
            if kw == "if":
                return [self._parse_if()]
            if kw == "while":
                self.ts.advance()
                if self.ts.at("IDENT", "if"):
                    # RustBackend stepped-for pattern: `while if __step >= 0 { cond_pos } else { cond_neg } {`
                    self.ts.advance()
                    self._parse_cond_expr()
                    self.ts.expect("PUNCT", "{")
                    cond = self._parse_cond_expr()
                    self.ts.expect("PUNCT", "}")
                    self.ts.expect("IDENT", "else")
                    self._skip_braces()
                else:
                    cond = self._parse_cond_expr()
                body = self._parse_block()
                return [WhileStmt(cond, body, span=sp)]
            if kw == "loop":
                self.ts.advance()
                body = self._parse_block()
                return [WhileStmt(BoolLit(True, span=sp), body, span=sp)]
            if kw == "for":
                return [self._parse_for()]
            if kw == "break":
                self.ts.advance()
                self.ts.expect("PUNCT", ";")
                return [BreakStmt(span=sp)]
            if kw == "continue":
                self.ts.advance()
                self.ts.expect("PUNCT", ";")
                return [ContinueStmt(span=sp)]
            if kw == "return":
                self.ts.advance()
                if self.ts.match("PUNCT", ";"):
                    return [ReturnStmt(None, span=sp)]
                val = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return [ReturnStmt(val, span=sp)]
            if kw == "println" and self.ts.peek(1).value == "!":
                return [self._parse_println()]

        expr = self._parse_expr()
        if self.ts.match("OP", "="):
            rhs = self._parse_expr()
            self.ts.expect("PUNCT", ";")
            return [AssignStmt(self._expr_to_lvalue(expr), rhs, span=sp)]
        for aug, bop in (
            ("+=", BinOpKind.ADD),
            ("-=", BinOpKind.SUB),
            ("*=", BinOpKind.MUL),
            ("/=", BinOpKind.IDIV),
            ("%=", BinOpKind.MOD),
        ):
            if self.ts.match("OP", aug):
                rhs = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return [AugAssignStmt(self._expr_to_lvalue(expr), bop, rhs, span=sp)]

        # Implicit expression return if no trailing semicolon right before `}`
        if self.ts.at("PUNCT", "}"):
            return [ReturnStmt(expr, span=sp)]
        self.ts.expect("PUNCT", ";")
        if isinstance(expr, _MapInsertStmtExpr):
            return [AssignStmt(IndexLValue(self._expr_to_lvalue(expr.obj), expr.key, span=sp), expr.val, span=sp)]
        if isinstance(expr, _StrPushStrStmtExpr):
            return [AugAssignStmt(self._expr_to_lvalue(expr.obj), BinOpKind.ADD, expr.rhs, span=sp)]
        return [ExprStmt(expr, span=sp)]

    def _parse_cond_expr(self) -> Expr:
        # In Rust, `if cond {` has `{` right after cond; guard struct-lit ambiguity by not parsing StructLit directly on VarExpr before `{`
        self._disallow_struct_lit = True
        try:
            return self._parse_expr()
        finally:
            self._disallow_struct_lit = False

    def _parse_if(self) -> IfStmt:
        sp = self.ts.expect("IDENT", "if").span
        # Handle `if let Some(__v) = m.get_mut(&k) { *__v += tv; }` emitted by RustBackend
        if self.ts.match("IDENT", "let"):
            self.ts.expect("IDENT", "Some")
            self.ts.expect("PUNCT", "(")
            vname = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ")")
            self.ts.expect("OP", "=")
            m_call = self._parse_cond_expr()
            body = self._parse_block()
            if (
                isinstance(m_call, _MapGetMutExpr)
                and len(body) == 1
                and isinstance(body[0], AugAssignStmt)
            ):
                return AugAssignStmt(  # type: ignore[return-value]
                    IndexLValue(self._expr_to_lvalue(m_call.obj), m_call.key, span=sp),
                    body[0].op,
                    body[0].value,
                    span=sp,
                )
            raise UnsupportedFeatureError("if let is only supported for internal map updates", sp)

        cond = self._parse_cond_expr()
        then_b = self._parse_block()
        else_b: list[Stmt] = []
        if self.ts.match("IDENT", "else"):
            if self.ts.at("IDENT", "if"):
                else_b = [self._parse_if()]
            else:
                else_b = self._parse_block()
        return IfStmt(cond, then_b, else_b, span=sp)

    def _parse_for(self) -> Stmt:
        sp = self.ts.expect("IDENT", "for").span
        key_var: str | None = None
        if self.ts.match("PUNCT", "("):
            key_var = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ",")
            var = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ")")
        else:
            var = self.ts.expect("IDENT").value
        self.ts.expect("IDENT", "in")
        self._disallow_struct_lit = True
        try:
            start_or_iter = self._parse_expr()
            if self.ts.at("OP", "..") or self.ts.at("OP", "..="):
                inclusive = self.ts.advance().value == "..="
                end = self._parse_expr()
                self._disallow_struct_lit = False
                body = self._parse_block()
                return ForRangeStmt(var, start_or_iter, end, inclusive, None, body, span=sp)
        finally:
            self._disallow_struct_lit = False
        body = self._parse_block()
        return ForEachStmt(var, key_var, start_or_iter, body, span=sp)

    def _parse_println(self) -> PrintStmt:
        sp = self.ts.expect("IDENT", "println").span
        self.ts.expect("OP", "!")
        self.ts.expect("PUNCT", "(")
        args: list[Expr] = []
        if not self.ts.at("PUNCT", ")"):
            fmt_tok = self.ts.expect("STR")
            if not self.ts.match("PUNCT", ","):
                # `println!("hello")`
                self.ts.expect("PUNCT", ")")
                return PrintStmt([StrLit(fmt_tok.value, span=fmt_tok.span)], span=sp)
            while not self.ts.at("PUNCT", ")"):
                arg = self._parse_expr()
                if isinstance(arg, BuiltinExpr) and arg.op == BuiltinKind.TO_STR:
                    arg = arg.args[0]
                args.append(arg)
                if not self.ts.match("PUNCT", ","):
                    break
        self.ts.expect("PUNCT", ")")
        self.ts.expect("PUNCT", ";")
        if args and fmt_tok.value.strip() and any(ch not in "{} \t" for ch in fmt_tok.value):
            # Interleave literal text segments around `{}` placeholders if hand-written
            parts = fmt_tok.value.split("{}")
            combined: list[Expr] = []
            for idx, p in enumerate(parts):
                p_clean = p.strip()
                if p_clean:
                    combined.append(StrLit(p_clean, span=fmt_tok.span))
                if idx < len(args):
                    combined.append(args[idx])
            return PrintStmt(combined, span=sp)
        return PrintStmt(args, span=sp)

    def _expr_to_lvalue(self, expr: Expr) -> LValue:
        if isinstance(expr, VarExpr):
            return VarLValue(expr.name, span=expr.span)
        if isinstance(expr, FieldAccess):
            return FieldLValue(self._expr_to_lvalue(expr.obj), expr.field_name, span=expr.span)
        if isinstance(expr, IndexAccess):
            return IndexLValue(self._expr_to_lvalue(expr.obj), expr.index, span=expr.span)
        raise ParseError("Invalid Rust assignment target", expr.span)

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.ts.match("OP", "||"):
            right = self._parse_and()
            left = BinOp(BinOpKind.OR, left, right, span=left.span)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_eq()
        while self.ts.match("OP", "&&"):
            right = self._parse_eq()
            left = BinOp(BinOpKind.AND, left, right, span=left.span)
        return left

    def _parse_eq(self) -> Expr:
        left = self._parse_rel()
        while self.ts.at("OP") and self.ts.peek().value in ("==", "!="):
            op_tok = self.ts.advance()
            right = self._parse_rel()
            left = BinOp(BinOpKind.EQ if op_tok.value == "==" else BinOpKind.NE, left, right, span=op_tok.span)
        return left

    def _parse_rel(self) -> Expr:
        left = self._parse_add()
        while self.ts.at("OP") and self.ts.peek().value in ("<", "<=", ">", ">="):
            op_tok = self.ts.advance()
            right = self._parse_add()
            kind = {"<": BinOpKind.LT, "<=": BinOpKind.LE, ">": BinOpKind.GT, ">=": BinOpKind.GE}[op_tok.value]
            left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.ts.at("OP") and self.ts.peek().value in ("+", "-"):
            op_tok = self.ts.advance()
            right = self._parse_mul()
            left = BinOp(BinOpKind.ADD if op_tok.value == "+" else BinOpKind.SUB, left, right, span=op_tok.span)
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_cast()
        while self.ts.at("OP") and self.ts.peek().value in ("*", "/", "%"):
            op_tok = self.ts.advance()
            right = self._parse_cast()
            if op_tok.value == "/":
                left = PendingDiv(left, right, span=op_tok.span)
            else:
                kind = BinOpKind.MUL if op_tok.value == "*" else BinOpKind.MOD
                left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_cast(self) -> Expr:
        expr = self._parse_unary()
        while self.ts.match("IDENT", "as"):
            ty_tok = self.ts.expect("IDENT")
            if ty_tok.value in ("i64", "i32", "isize"):
                if not (isinstance(expr, BuiltinExpr) and expr.op in (BuiltinKind.FLOOR, BuiltinKind.CEIL, BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN)):
                    expr = BuiltinExpr(BuiltinKind.TO_INT, [expr], span=ty_tok.span)
            elif ty_tok.value in ("f64", "f32"):
                expr = BuiltinExpr(BuiltinKind.TO_FLOAT, [expr], span=ty_tok.span)
            elif ty_tok.value == "usize":
                pass  # index cast
            else:
                raise UnsupportedFeatureError(f"Unsupported cast 'as {ty_tok.value}'", ty_tok.span)
        return expr

    def _parse_unary(self) -> Expr:
        if self.ts.match("OP", "-"):
            sp = self.ts.peek().span
            op = self._parse_unary()
            if isinstance(op, IntLit):
                return IntLit(-op.value, span=sp)
            if isinstance(op, FloatLit):
                return FloatLit(-op.value, span=sp)
            return UnaryOp(UnaryOpKind.NEG, op, span=sp)
        if self.ts.match("OP", "!"):
            sp = self.ts.peek().span
            return UnaryOp(UnaryOpKind.NOT, self._parse_unary(), span=sp)
        if self.ts.match("OP", "&"):
            self.ts.match("IDENT", "mut")
            return self._parse_unary()
        if self.ts.match("OP", "*"):
            return self._parse_unary()
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self.ts.match("PUNCT", "."):
                member = self.ts.expect("IDENT")
                # Optional turbofish `::<...>`
                turbo = ""
                if self.ts.at("OP", "::"):
                    self.ts.advance()
                    turbo = self._skip_turbofish()
                if self.ts.match("PUNCT", "("):
                    args = self._parse_arg_list()
                    expr = self._lower_method(expr, member.value, args, member.span, turbo)
                else:
                    expr = FieldAccess(expr, member.value, span=member.span)
            elif self.ts.match("PUNCT", "["):
                # Range slice `arr[a..b]` vs normal index `arr[i]`
                lo = self._parse_expr()
                if self.ts.match("OP", ".."):
                    hi = self._parse_expr()
                    self.ts.expect("PUNCT", "]")
                    expr = PendingSlice(expr, lo, hi, span=expr.span)
                else:
                    self.ts.expect("PUNCT", "]")
                    expr = IndexAccess(expr, lo, span=expr.span)
            else:
                break
        return expr

    def _skip_turbofish(self) -> str:
        self.ts.expect("OP", "<")
        depth = 1
        inner: list[str] = []
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "OP" and t.value == "<":
                depth += 1
            elif t.kind == "OP" and t.value == ">":
                depth -= 1
                if depth == 0:
                    break
            inner.append(t.value)
        return "".join(inner)

    def _lower_method(self, obj: Expr, m: str, args: list[Expr], sp: SourceSpan, turbo: str = "") -> Expr:
        if m in ("clone", "cloned", "to_string", "to_vec", "as_str", "iter", "keys"):
            if m == "keys" and not args:
                return _MapKeysPendingExpr(obj, sp)
            if m == "cloned" and isinstance(obj, _MapKeysPendingExpr):
                return obj
            return obj
        if m == "collect" and isinstance(obj, _MapKeysPendingExpr):
            return BuiltinExpr(BuiltinKind.MAP_KEYS, [obj.obj], span=sp)
        if m == "collect" and isinstance(obj, _CharsPendingExpr):
            return obj
        if m == "pg_fmt" and not args:
            return BuiltinExpr(BuiltinKind.TO_STR, [obj], span=sp)
        if m == "push" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.LIST_PUSH, [obj, args[0]], span=sp)
        if m == "push_str" and len(args) == 1:
            return _StrPushStrStmtExpr(obj, args[0], sp)
        if m == "pop" and not args:
            return _PopPendingExpr(obj, sp)
        if m == "expect" and isinstance(obj, _PopPendingExpr):
            return BuiltinExpr(BuiltinKind.LIST_POP, [obj.obj], span=sp)
        if m == "expect" and isinstance(obj, _MapGetPendingExpr):
            return IndexAccess(obj.obj, obj.key, span=sp)
        if m == "expect" and isinstance(obj, _ParsePendingExpr):
            return BuiltinExpr(obj.kind, [obj.obj], span=sp)
        if m == "len" and not args:
            return PendingLen(obj, sp)
        if m == "contains" and len(args) == 1:
            return PendingContains(obj, args[0], span=sp)
        if m == "contains_key" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_HAS, [obj, args[0]], span=sp)
        if m == "insert" and len(args) == 2:
            return _MapInsertStmtExpr(obj, args[0], args[1], sp)
        if m == "remove" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_REMOVE, [obj, args[0]], span=sp)
        if m == "get" and len(args) == 1:
            return _MapGetPendingExpr(obj, args[0], sp)
        if m == "get_mut" and len(args) == 1:
            return _MapGetMutExpr(obj, args[0], sp)
        if m == "unwrap_or_else" and len(args) == 1 and isinstance(obj, _MapGetPendingExpr):
            return BuiltinExpr(BuiltinKind.MAP_GET_OR, [obj.obj, obj.key, args[0]], span=sp)
        if m == "to_uppercase" and not args:
            return BuiltinExpr(BuiltinKind.STR_UPPER, [obj], span=sp)
        if m == "to_lowercase" and not args:
            return BuiltinExpr(BuiltinKind.STR_LOWER, [obj], span=sp)
        if m == "trim" and not args:
            return BuiltinExpr(BuiltinKind.STR_TRIM, [obj], span=sp)
        if m == "join" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_JOIN, [obj, args[0]], span=sp)
        if m == "replace" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_REPLACE, [obj, args[0], args[1]], span=sp)
        if m == "abs" and not args:
            return BuiltinExpr(BuiltinKind.ABS, [obj], span=sp)
        if m == "min" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MIN, [obj, args[0]], span=sp)
        if m == "max" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAX, [obj, args[0]], span=sp)
        if m == "sqrt" and not args:
            return BuiltinExpr(BuiltinKind.SQRT, [obj], span=sp)
        if m == "floor" and not args:
            return BuiltinExpr(BuiltinKind.FLOOR, [obj], span=sp)
        if m == "ceil" and not args:
            return BuiltinExpr(BuiltinKind.CEIL, [obj], span=sp)
        if m == "parse" and not args:
            kind = BuiltinKind.TO_FLOAT if "f64" in turbo or "f32" in turbo else BuiltinKind.TO_INT
            return _ParsePendingExpr(obj, kind, sp)
        if m == "chars" and not args:
            return _CharsPendingExpr(obj, sp)
        if m == "count" and isinstance(obj, _CharsPendingExpr):
            return BuiltinExpr(BuiltinKind.STR_LEN, [obj.obj], span=sp)
        if m == "skip" and len(args) == 1 and isinstance(obj, _CharsPendingExpr):
            return _SubstrSkipExpr(obj.obj, args[0], sp)
        if m == "take" and len(args) == 1 and isinstance(obj, _SubstrSkipExpr):
            return _SubstrTakeExpr(obj.obj, obj.start, args[0], sp)
        if m == "collect" and isinstance(obj, _SubstrTakeExpr):
            hi = BinOp(BinOpKind.ADD, obj.start, obj.count, span=sp)
            return BuiltinExpr(BuiltinKind.STR_SUBSTR, [obj.obj, obj.start, hi], span=sp)
        if m == "nth" and len(args) == 1 and isinstance(obj, _CharsPendingExpr):
            return _CharAtPendingExpr(obj.obj, args[0], sp)
        if m == "map" and len(args) == 1:
            if isinstance(obj, (_MapIterPendingExpr, _CharsPendingExpr, _CharAtPendingExpr)):
                return obj
            return obj
        if m == "unwrap_or_default" and isinstance(obj, _CharAtPendingExpr):
            return BuiltinExpr(BuiltinKind.STR_CHAR_AT, [obj.obj, obj.idx], span=sp)
        if m == "max" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAX, [obj, args[0]], span=sp)
        raise UnsupportedFeatureError(f"Unsupported Rust method '.{m}()'", sp)

    def _parse_arg_list(self) -> list[Expr]:
        args: list[Expr] = []
        while not self.ts.at("PUNCT", ")"):
            # Handle zero-arg closure `|| expr` (e.g. unwrap_or_else(|| def))
            if self.ts.match("OP", "||"):
                args.append(self._parse_expr())
            elif self.ts.match("OP", "|"):
                # Single/tuple closure `|(k, v)| ...` or `|c| ...`
                while not self.ts.at("OP", "|") and not self.ts.at("EOF"):
                    self.ts.advance()
                self.ts.expect("OP", "|")
                args.append(self._parse_expr())
            else:
                args.append(self._parse_expr())
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", ")")
        return args

    def _parse_primary(self) -> Expr:
        tok = self.ts.peek()
        sp = tok.span
        if tok.kind == "INT":
            self.ts.advance()
            return IntLit(int(tok.value), span=sp)
        if tok.kind == "FLOAT":
            self.ts.advance()
            return FloatLit(float(tok.value), span=sp)
        if tok.kind == "STR":
            self.ts.advance()
            return StrLit(tok.value, span=sp)
        if tok.kind == "IDENT":
            if tok.value == "true":
                self.ts.advance()
                return BoolLit(True, span=sp)
            if tok.value == "false":
                self.ts.advance()
                return BoolLit(False, span=sp)
            if tok.value == "vec" and self.ts.peek(1).value == "!":
                self.ts.advance()
                self.ts.advance()
                self.ts.expect("PUNCT", "[")
                elems: list[Expr] = []
                while not self.ts.at("PUNCT", "]"):
                    elems.append(self._parse_expr())
                    if not self.ts.match("PUNCT", ","):
                        break
                self.ts.expect("PUNCT", "]")
                return ListLit(elems, span=sp)
            if tok.value == "format" and self.ts.peek(1).value == "!":
                self.ts.advance()
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                fmt = self.ts.expect("STR").value
                fargs: list[Expr] = []
                while self.ts.match("PUNCT", ","):
                    if self.ts.at("PUNCT", ")"):
                        break
                    fargs.append(self._parse_expr())
                self.ts.expect("PUNCT", ")")
                if fmt == "{}{}" and len(fargs) == 2:
                    return BinOp(BinOpKind.ADD, fargs[0], fargs[1], span=sp)
                raise UnsupportedFeatureError("format! only supported for string concatenation", sp)

            # Qualified path e.g. BTreeMap::new(), BTreeMap::from(...), std::cmp::min(...)
            if self.ts.peek(1).value == "::":
                parts = [self.ts.advance().value]
                while self.ts.match("OP", "::"):
                    parts.append(self.ts.expect("IDENT").value)
                path = "::".join(parts)
                self.ts.expect("PUNCT", "(")
                args = self._parse_arg_list()
                if path == "BTreeMap::new" and not args:
                    return MapLit([], span=sp)
                if path == "BTreeMap::from" and len(args) == 1 and isinstance(args[0], ListLit):
                    entries: list[tuple[Expr, Expr]] = []
                    for item in args[0].elems:
                        if not isinstance(item, _TupleLitExpr) or len(item.elems) != 2:
                            raise ParseError("BTreeMap::from expects [(k, v), ...]", sp)
                        entries.append((item.elems[0], item.elems[1]))
                    return MapLit(entries, span=sp)
                if path == "std::cmp::min" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
                if path == "std::cmp::max" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
                raise UnsupportedFeatureError(f"Unsupported Rust path call '{path}'", sp)

            ident = self.ts.advance().value
            # Struct literal `Point { x: 1, y: 2 }`
            if ident in self.struct_names and not getattr(self, "_disallow_struct_lit", False) and self.ts.at("PUNCT", "{"):
                self.ts.advance()
                fields: list[tuple[str, Expr]] = []
                while not self.ts.at("PUNCT", "}"):
                    fname = self.ts.expect("IDENT").value
                    self.ts.expect("PUNCT", ":")
                    fval = self._parse_expr()
                    fields.append((fname, fval))
                    if not self.ts.match("PUNCT", ","):
                        break
                self.ts.expect("PUNCT", "}")
                return StructLit(ident, fields, span=sp)

            if self.ts.match("PUNCT", "("):
                args = self._parse_arg_list()
                if ident == "_pg_fdiv" and len(args) == 2:
                    return BinOp(BinOpKind.FLOOR_DIV, args[0], args[1], span=sp)
                return CallExpr(ident, args, span=sp)
            return VarExpr(ident, span=sp)

        if self.ts.match("PUNCT", "["):
            elems = []
            while not self.ts.at("PUNCT", "]"):
                elems.append(self._parse_expr())
                if not self.ts.match("PUNCT", ","):
                    break
            self.ts.expect("PUNCT", "]")
            return ListLit(elems, span=sp)

        if self.ts.match("PUNCT", "("):
            first = self._parse_expr()
            if self.ts.match("PUNCT", ","):
                elems = [first]
                while not self.ts.at("PUNCT", ")"):
                    elems.append(self._parse_expr())
                    if not self.ts.match("PUNCT", ","):
                        break
                self.ts.expect("PUNCT", ")")
                return _TupleLitExpr(elems, sp)
            self.ts.expect("PUNCT", ")")
            return first

        # Block expression `{ let __sep_v = ...; ... }` emitted by RustBackend for STR_SPLIT
        if self.ts.at("PUNCT", "{"):
            return self._parse_split_block_expr(sp)

        raise ParseError(f"Unexpected Rust token {tok.kind}({tok.value!r})", sp)

    def _parse_split_block_expr(self, sp: SourceSpan) -> Expr:
        # Specifically handles RustBackend's `{ let __sep_v = EXPR; let __sep = __sep_v.as_str(); if __sep.is_empty() { S.chars()... } else { S.split(__sep)... } }`
        self.ts.expect("PUNCT", "{")
        self.ts.expect("IDENT", "let")
        self.ts.expect("IDENT", "__sep_v")
        self.ts.expect("OP", "=")
        sep_expr = self._parse_expr()
        self.ts.expect("PUNCT", ";")
        while not self.ts.at("IDENT", "if") and not self.ts.at("EOF"):
            self.ts.advance()
        self.ts.expect("IDENT", "if")
        while not self.ts.at("PUNCT", "{") and not self.ts.at("EOF"):
            self.ts.advance()
        self.ts.expect("PUNCT", "{")
        s_expr = self._parse_expr()
        self._skip_until_matching_brace_from_inside()
        self.ts.expect("IDENT", "else")
        self._skip_braces()
        self.ts.expect("PUNCT", "}")
        if isinstance(s_expr, _CharsPendingExpr):
            s_expr = s_expr.obj
        return BuiltinExpr(BuiltinKind.STR_SPLIT, [s_expr, sep_expr], span=sp)

    def _skip_until_matching_brace_from_inside(self) -> None:
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "PUNCT" and t.value == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.value == "}":
                depth -= 1


class _TupleLitExpr(Expr):
    def __init__(self, elems: list[Expr], span: SourceSpan) -> None:
        super().__init__(span=span)
        self.elems = elems


class _PopPendingExpr(Expr):
    def __init__(self, obj: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj


class _MapGetPendingExpr(Expr):
    def __init__(self, obj: Expr, key: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key


class _MapGetMutExpr(Expr):
    def __init__(self, obj: Expr, key: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key


class _MapKeysPendingExpr(Expr):
    def __init__(self, obj: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj


class _MapIterPendingExpr(Expr):
    pass


class _MapInsertStmtExpr(Expr):
    def __init__(self, obj: Expr, key: Expr, val: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key
        self.val = val


class _StrPushStrStmtExpr(Expr):
    def __init__(self, obj: Expr, rhs: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.rhs = rhs


class _ParsePendingExpr(Expr):
    def __init__(self, obj: Expr, kind: BuiltinKind, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.kind = kind


class _CharsPendingExpr(Expr):
    def __init__(self, obj: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj


class _SubstrSkipExpr(Expr):
    def __init__(self, obj: Expr, start: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.start = start


class _SubstrTakeExpr(Expr):
    def __init__(self, obj: Expr, start: Expr, count: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.start = start
        self.count = count


class _CharAtPendingExpr(Expr):
    def __init__(self, obj: Expr, idx: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.idx = idx


def parse_rust(source: str, filename: str = "<rust>") -> Program:
    return RustFrontend(source, filename).parse()
