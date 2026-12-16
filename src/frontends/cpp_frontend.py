"""C++20 subset frontend -> Universal Typed IR."""

from __future__ import annotations

from frontends.lexer import Lexer, TokenStream
from frontends.poly import PendingContains, PendingLen, resolve_poly_builtins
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


_CPP_HELPERS = {
    "_pg_fdiv", "_pg_fmt", "_pg_upper", "_pg_lower", "_pg_trim",
    "_pg_split", "_pg_join", "_pg_replace", "_pg_substr", "_pg_char_at", "_pg_slice",
    "_pg_pop", "_pg_map_keys", "_pg_map_get_or",
}


class CppFrontend:
    """Recursive-descent C++20 parser -> Polyglot-IR."""

    def __init__(self, source: str, filename: str = "<cpp>") -> None:
        self.tokens = Lexer(
            source,
            filename,
            hash_comments=True,
            double_ops=(
                "==", "!=", "<=", ">=", "&&", "||", "::", "+=", "-=", "*=", "/=", "%=", "++", "--", "<<", ">>",
            ),
        ).tokenize()
        self.ts = TokenStream(self.tokens)
        self.filename = filename
        self.struct_names: set[str] = set()
        self.struct_fields: dict[str, list[str]] = {}

    def parse(self) -> Program:
        structs: list[StructDef] = []
        functions: list[FuncDef] = []

        while not self.ts.at("EOF"):
            if self.ts.at("PUNCT", ";"):
                self.ts.advance()
                continue
            if self.ts.at("IDENT", "using"):
                self._skip_until_semi()
                continue
            if self.ts.at("IDENT", "template"):
                self._skip_template_decl()
                continue
            if self.ts.at("IDENT", "static") or self.ts.at("IDENT", "inline"):
                self._skip_helper_or_parse(functions)
                continue
            if self.ts.at("IDENT", "struct"):
                sdef = self._parse_struct_or_fwd()
                if sdef is not None:
                    structs.append(sdef)
                continue
            if self.ts.at("IDENT", "class"):
                raise UnsupportedFeatureError("Use 'struct' instead of 'class' in C++", self.ts.peek().span)
            if self.ts.at("IDENT", "namespace"):
                raise UnsupportedFeatureError("Custom namespaces are not supported", self.ts.peek().span)

            fn = self._parse_func_or_fwd()
            if fn is not None:
                functions.append(fn)

        return resolve_poly_builtins(Program(structs=structs, functions=functions))

    def _skip_until_semi(self) -> None:
        while not self.ts.at("PUNCT", ";") and not self.ts.at("EOF"):
            self.ts.advance()
        self.ts.match("PUNCT", ";")

    def _skip_braces(self) -> None:
        self.ts.expect("PUNCT", "{")
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "PUNCT" and t.value == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.value == "}":
                depth -= 1

    def _skip_template_decl(self) -> None:
        self.ts.expect("IDENT", "template")
        self.ts.expect("OP", "<")
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "OP" and t.value == "<":
                depth += 1
            elif t.kind == "OP" and t.value == ">":
                depth -= 1
        while not self.ts.at("PUNCT", ";") and not self.ts.at("PUNCT", "{") and not self.ts.at("EOF"):
            self.ts.advance()
        if self.ts.at("PUNCT", "{"):
            self._skip_braces()
        else:
            self.ts.match("PUNCT", ";")

    def _skip_helper_or_parse(self, functions: list[FuncDef]) -> None:
        while self.ts.at("IDENT") and self.ts.peek().value in ("static", "inline"):
            self.ts.advance()
        fn = self._parse_func_or_fwd()
        if fn is not None:
            functions.append(fn)

    def _parse_type(self) -> IRType:
        self.ts.match("IDENT", "const")
        # Handle std::string, std::vector<T>, std::map<K, V>
        name = self._parse_qualified_name()
        if name in ("int64_t", "int", "long", "size_t"):
            ty: IRType = INT_TYPE
        elif name in ("double", "float"):
            ty = FLOAT_TYPE
        elif name == "bool":
            ty = BOOL_TYPE
        elif name in ("std::string", "string"):
            ty = STR_TYPE
        elif name == "void":
            ty = VOID_TYPE
        elif name in ("std::vector", "vector"):
            self.ts.expect("OP", "<")
            el = self._parse_type()
            self._expect_gt()
            ty = ListType(el)
        elif name in ("std::map", "map"):
            self.ts.expect("OP", "<")
            k = self._parse_type()
            self.ts.expect("PUNCT", ",")
            v = self._parse_type()
            self._expect_gt()
            ty = MapType(k, v)
        elif name in self.struct_names:
            ty = StructType(name)
        else:
            raise UnsupportedFeatureError(f"Unsupported C++ type '{name}'", self.ts.peek().span)
        return ty

    def _expect_gt(self) -> None:
        if self.ts.match("OP", ">"):
            return
        # Handle `>>` token closing nested templates like `std::vector<std::vector<int64_t>>`
        if self.ts.at("OP", ">>"):
            tok = self.ts.advance()
            # Push back one `>` token right at current position
            from frontends.lexer import Token
            self.ts.tokens.insert(self.ts.idx, Token("OP", ">", tok.span))
            return
        self.ts.expect("OP", ">")

    def _parse_qualified_name(self) -> str:
        parts = [self.ts.expect("IDENT").value]
        while self.ts.match("OP", "::"):
            parts.append(self.ts.expect("IDENT").value)
        return "::".join(parts)

    def _parse_struct_or_fwd(self) -> StructDef | None:
        sp = self.ts.expect("IDENT", "struct").span
        name = self.ts.expect("IDENT").value
        self.struct_names.add(name)
        if self.ts.match("PUNCT", ";"):
            return None
        self.ts.expect("PUNCT", "{")
        fields: list[Param] = []
        while not self.ts.at("PUNCT", "}"):
            # Skip `bool operator==(const S&) const = default;`
            if self.ts.at("IDENT", "bool") and self.ts.peek(1).value == "operator":
                self._skip_until_semi()
                continue
            fty = self._parse_type()
            fname = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ";")
            fields.append(Param(fname, fty, span=sp))
        self.ts.expect("PUNCT", "}")
        self.ts.match("PUNCT", ";")
        self.struct_fields[name] = [f.name for f in fields]
        return StructDef(name, fields, span=sp)

    def _parse_func_or_fwd(self) -> FuncDef | None:
        sp = self.ts.peek().span
        ret_ty = self._parse_type()
        name = self.ts.expect("IDENT").value
        if name in _CPP_HELPERS:
            self.ts.expect("PUNCT", "(")
            while not self.ts.at("PUNCT", ")") and not self.ts.at("EOF"):
                self.ts.advance()
            self.ts.expect("PUNCT", ")")
            if self.ts.match("PUNCT", ";"):
                return None
            self._skip_braces()
            return None
        self.ts.expect("PUNCT", "(")
        params: list[Param] = []
        if not (self.ts.at("IDENT", "void") and self.ts.peek(1).value == ")"):
            while not self.ts.at("PUNCT", ")"):
                is_const = self.ts.match("IDENT", "const") is not None
                pty = self._parse_type()
                is_ref = self.ts.match("OP", "&") is not None
                if self.ts.match("OP", "*"):
                    raise UnsupportedFeatureError("Raw pointer parameters unsupported in C++; use references", self.ts.peek().span)
                pname = self.ts.expect("IDENT").value
                mode = ParamMode.INOUT if (is_ref and not is_const) else ParamMode.IN
                params.append(Param(pname, pty, mode, span=sp))
                if not self.ts.match("PUNCT", ","):
                    break
        else:
            self.ts.advance()
        self.ts.expect("PUNCT", ")")
        if self.ts.match("PUNCT", ";"):
            return None
        body = self._parse_block()
        if name == "main":
            ret_ty = VOID_TYPE
        return FuncDef(name, params, ret_ty, body, span=sp)

    def _parse_block(self) -> list[Stmt]:
        self.ts.expect("PUNCT", "{")
        out: list[Stmt] = []
        while not self.ts.at("PUNCT", "}") and not self.ts.at("EOF"):
            if self.ts.at("PUNCT", ";"):
                self.ts.advance()
                continue
            st = self._parse_stmt()
            if st is not None:
                out.append(st)
        self.ts.expect("PUNCT", "}")
        return out

    def _looks_like_type_start(self) -> bool:
        t = self.ts.peek()
        if t.kind != "IDENT":
            return False
        if t.value in ("auto", "const", "int64_t", "int", "long", "double", "float", "bool", "string", "size_t"):
            return True
        if t.value == "std" and self.ts.peek(1).value == "::":
            return self.ts.peek(2).value in ("string", "vector", "map")
        if t.value in ("vector", "map") and self.ts.peek(1).value == "<":
            return True
        if t.value in self.struct_names and self.ts.peek(1).kind == "IDENT":
            return True
        return False

    def _parse_stmt(self) -> Stmt | None:
        tok = self.ts.peek()
        sp = tok.span

        # Ignore `(void)param;` unused-param silencer (only when single ident before `;`)
        if (
            self.ts.at("PUNCT", "(")
            and self.ts.peek(1).value == "void"
            and self.ts.peek(2).value == ")"
            and self.ts.peek(3).kind == "IDENT"
            and self.ts.peek(4).value == ";"
        ):
            while not self.ts.at("PUNCT", ";") and not self.ts.at("EOF"):
                self.ts.advance()
            self.ts.match("PUNCT", ";")
            return None

        if tok.kind == "IDENT":
            kw = tok.value
            if kw in ("goto", "switch", "try", "catch", "throw"):
                raise UnsupportedFeatureError(f"Unsupported C++ keyword '{kw}'", sp)
            if kw == "if":
                return self._parse_if()
            if kw == "while":
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                cond = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                return WhileStmt(cond, self._parse_block(), span=sp)
            if kw == "for":
                return self._parse_for()
            if kw == "break":
                self.ts.advance()
                self.ts.expect("PUNCT", ";")
                return BreakStmt(span=sp)
            if kw == "continue":
                self.ts.advance()
                self.ts.expect("PUNCT", ";")
                return ContinueStmt(span=sp)
            if kw == "return":
                self.ts.advance()
                if self.ts.match("PUNCT", ";"):
                    return ReturnStmt(None, span=sp)
                val = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return ReturnStmt(val, span=sp)

        if self._looks_like_type_start():
            if self.ts.at("IDENT", "auto"):
                self.ts.advance()
                ty: IRType | None = None
            else:
                ty = self._parse_type()
            name = self.ts.expect("IDENT").value
            self.ts.expect("OP", "=")
            init = self._parse_expr()
            self.ts.expect("PUNCT", ";")
            return VarDecl(name, ty, init, span=sp)

        # std::cout << ... << "\n";
        if tok.kind == "IDENT" and tok.value == "std" and self.ts.peek(1).value == "::" and self.ts.peek(2).value == "cout":
            self.ts.advance()
            self.ts.advance()
            self.ts.advance()
            args: list[Expr] = []
            while self.ts.match("OP", "<<"):
                e = self._parse_shift_item()
                if isinstance(e, StrLit) and e.value in (" ", "\n"):
                    continue
                if isinstance(e, VarExpr) and e.name == "std::endl":
                    continue
                if isinstance(e, BuiltinExpr) and e.op == BuiltinKind.TO_STR:
                    e = e.args[0]
                args.append(e)
            self.ts.expect("PUNCT", ";")
            return PrintStmt(args, span=sp)

        expr = self._parse_expr()
        if self.ts.match("OP", "="):
            rhs = self._parse_expr()
            self.ts.expect("PUNCT", ";")
            return AssignStmt(self._expr_to_lvalue(expr), rhs, span=sp)
        for aug, bop in (("+=", BinOpKind.ADD), ("-=", BinOpKind.SUB), ("*=", BinOpKind.MUL), ("/=", BinOpKind.IDIV), ("%=", BinOpKind.MOD)):
            if self.ts.match("OP", aug):
                rhs = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return AugAssignStmt(self._expr_to_lvalue(expr), bop, rhs, span=sp)
        if self.ts.match("OP", "++"):
            self.ts.expect("PUNCT", ";")
            return AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.ADD, IntLit(1, span=sp), span=sp)
        if self.ts.match("OP", "--"):
            self.ts.expect("PUNCT", ";")
            return AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.SUB, IntLit(1, span=sp), span=sp)

        self.ts.expect("PUNCT", ";")
        return ExprStmt(expr, span=sp)

    def _parse_shift_item(self) -> Expr:
        # Handle `std::endl` or any expression up to `<<` or `;`
        if self.ts.at("IDENT", "std") and self.ts.peek(1).value == "::" and self.ts.peek(2).value == "endl":
            sp = self.ts.advance().span
            self.ts.advance()
            self.ts.advance()
            return VarExpr("std::endl", span=sp)
        return self._parse_or()

    def _parse_if(self) -> IfStmt:
        sp = self.ts.expect("IDENT", "if").span
        self.ts.expect("PUNCT", "(")
        cond = self._parse_expr()
        self.ts.expect("PUNCT", ")")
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
        self.ts.expect("PUNCT", "(")
        # Range-based for: `for (const auto& x : iter)` or `for (auto x : iter)`
        is_range_for = False
        save_idx = self.ts.idx
        # Lookahead for `:` at paren depth 0 before `;`
        pdepth = 0
        j = save_idx
        while j < len(self.ts.tokens):
            tk = self.ts.tokens[j]
            if tk.kind == "PUNCT" and tk.value == "(":
                pdepth += 1
            elif tk.kind == "PUNCT" and tk.value == ")":
                if pdepth == 0:
                    break
                pdepth -= 1
            elif pdepth == 0 and tk.kind == "PUNCT" and tk.value == ":":
                is_range_for = True
                break
            elif pdepth == 0 and tk.kind == "PUNCT" and tk.value == ";":
                break
            j += 1

        if is_range_for:
            self.ts.match("IDENT", "const")
            if self.ts.at("IDENT", "auto"):
                self.ts.advance()
            else:
                self._parse_type()
            self.ts.match("OP", "&")
            var = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ":")
            it = self._parse_expr()
            self.ts.expect("PUNCT", ")")
            body = self._parse_block()
            # Recognize CppBackend's `for (const auto& __pg_t0 : m) { auto k = __pg_t0.first; auto v = __pg_t0.second; ... }`
            if (
                var.startswith("__pg_t")
                and body
                and isinstance(body[0], VarDecl)
                and isinstance(body[0].init, FieldAccess)
                and isinstance(body[0].init.obj, VarExpr)
                and body[0].init.obj.name == var
                and body[0].init.field_name == "first"
            ):
                k_name = body[0].name
                if (
                    len(body) >= 2
                    and isinstance(body[1], VarDecl)
                    and isinstance(body[1].init, FieldAccess)
                    and isinstance(body[1].init.obj, VarExpr)
                    and body[1].init.obj.name == var
                    and body[1].init.field_name == "second"
                ):
                    v_name = body[1].name
                    return ForEachStmt(v_name, k_name, it, body[2:], span=sp)
                return ForEachStmt(k_name, None, it, body[1:], span=sp)
            return ForEachStmt(var, None, it, body, span=sp)

        # C-style for loop
        if self._looks_like_type_start():
            self._parse_type()
        var = self.ts.expect("IDENT").value
        self.ts.expect("OP", "=")
        start = self._parse_expr()
        step_expr: Expr | None = None
        end_var: str | None = None
        step_var: str | None = None
        end_from_decl: Expr | None = None
        if self.ts.match("PUNCT", ","):
            end_var = self.ts.expect("IDENT").value
            self.ts.expect("OP", "=")
            end_from_decl = self._parse_expr()
            self.ts.expect("PUNCT", ",")
            step_var = self.ts.expect("IDENT").value
            self.ts.expect("OP", "=")
            step_expr = self._parse_expr()
        self.ts.expect("PUNCT", ";")

        if step_expr is not None:
            while not self.ts.at("OP", "<") and not self.ts.at("OP", "<="):
                self.ts.advance()
            inclusive = self.ts.advance().value == "<="
            end = end_from_decl if end_from_decl is not None else self._parse_expr()
            while not self.ts.at("PUNCT", ";"):
                self.ts.advance()
        else:
            self.ts.expect("IDENT", var)
            cmp_tok = self.ts.expect("OP")
            if cmp_tok.value not in ("<", "<="):
                raise UnsupportedFeatureError("for-range loop must use '<' or '<='", cmp_tok.span)
            inclusive = cmp_tok.value == "<="
            end = self._parse_expr()
        self.ts.expect("PUNCT", ";")

        self.ts.expect("IDENT", var)
        if self.ts.match("OP", "++"):
            pass
        elif self.ts.match("OP", "+="):
            if step_expr is None:
                step_expr = self._parse_expr()
            else:
                self.ts.expect("IDENT", step_var)
        else:
            raise UnsupportedFeatureError("Unsupported for-loop update", self.ts.peek().span)
        self.ts.expect("PUNCT", ")")
        body = self._parse_block()
        return ForRangeStmt(var, start, end, inclusive, step_expr, body, span=sp)

    def _expr_to_lvalue(self, expr: Expr) -> LValue:
        if isinstance(expr, VarExpr):
            return VarLValue(expr.name, span=expr.span)
        if isinstance(expr, FieldAccess):
            return FieldLValue(self._expr_to_lvalue(expr.obj), expr.field_name, span=expr.span)
        if isinstance(expr, IndexAccess):
            return IndexLValue(self._expr_to_lvalue(expr.obj), expr.index, span=expr.span)
        raise ParseError("Invalid C++ assignment target", expr.span)

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.ts.match("OP", "||"):
            left = BinOp(BinOpKind.OR, left, self._parse_and(), span=left.span)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_eq()
        while self.ts.match("OP", "&&"):
            left = BinOp(BinOpKind.AND, left, self._parse_eq(), span=left.span)
        return left

    def _parse_eq(self) -> Expr:
        left = self._parse_rel()
        while self.ts.at("OP") and self.ts.peek().value in ("==", "!="):
            op = self.ts.advance()
            right = self._parse_rel()
            # Recognize `std::find(v.begin(), v.end(), x) != v.end()` / `m.find(k) != m.end()` / `s.find(sub) != std::string::npos`
            if isinstance(left, _FindPendingExpr):
                is_ne = op.value == "!="
                if left.kind == "vec":
                    res: Expr = BuiltinExpr(BuiltinKind.LIST_CONTAINS, [left.obj, left.arg], span=op.span)
                    return res if is_ne else UnaryOp(UnaryOpKind.NOT, res, span=op.span)
                if left.kind == "str":
                    res = BuiltinExpr(BuiltinKind.STR_CONTAINS, [left.obj, left.arg], span=op.span)
                    return res if is_ne else UnaryOp(UnaryOpKind.NOT, res, span=op.span)
                if left.kind == "map":
                    res = BuiltinExpr(BuiltinKind.MAP_HAS, [left.obj, left.arg], span=op.span)
                    return res if is_ne else UnaryOp(UnaryOpKind.NOT, res, span=op.span)
                if left.kind == "map_or_str":
                    if isinstance(right, VarExpr) and right.name == "std::string::npos":
                        res = BuiltinExpr(BuiltinKind.STR_CONTAINS, [left.obj, left.arg], span=op.span)
                    else:
                        res = BuiltinExpr(BuiltinKind.MAP_HAS, [left.obj, left.arg], span=op.span)
                    return res if is_ne else UnaryOp(UnaryOpKind.NOT, res, span=op.span)
            left = BinOp(BinOpKind.EQ if op.value == "==" else BinOpKind.NE, left, right, span=op.span)
        return left

    def _parse_rel(self) -> Expr:
        left = self._parse_add()
        while self.ts.at("OP") and self.ts.peek().value in ("<", "<=", ">", ">="):
            op = self.ts.advance()
            right = self._parse_add()
            kind = {"<": BinOpKind.LT, "<=": BinOpKind.LE, ">": BinOpKind.GT, ">=": BinOpKind.GE}[op.value]
            left = BinOp(kind, left, right, span=op.span)
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.ts.at("OP") and self.ts.peek().value in ("+", "-"):
            op = self.ts.advance()
            right = self._parse_mul()
            left = BinOp(BinOpKind.ADD if op.value == "+" else BinOpKind.SUB, left, right, span=op.span)
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self.ts.at("OP") and self.ts.peek().value in ("*", "/", "%"):
            op = self.ts.advance()
            right = self._parse_unary()
            # `/` on ints vs floats will be resolved by typechecker or shallow type:
            # In C++ `a / b` on ints is IDIV; on floats is FDIV!
            kind = {"*": BinOpKind.MUL, "/": _CPP_DIV_SENTINEL, "%": BinOpKind.MOD}[op.value]  # type: ignore[dict-item]
            if op.value == "/":
                left = _CppDivExpr(left, right, op.span)
            else:
                left = BinOp(kind, left, right, span=op.span)
        return left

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
        # C-style `(void)expr`
        if self.ts.at("PUNCT", "(") and self.ts.peek(1).value == "void" and self.ts.peek(2).value == ")":
            self.ts.advance()
            self.ts.advance()
            self.ts.advance()
            return self._parse_unary()
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self.ts.match("PUNCT", "."):
                member = self.ts.expect("IDENT")
                if self.ts.match("PUNCT", "("):
                    args = self._parse_arg_list()
                    expr = self._lower_method(expr, member.value, args, member.span)
                else:
                    expr = FieldAccess(expr, member.value, span=member.span)
            elif self.ts.match("PUNCT", "["):
                idx = self._parse_expr()
                self.ts.expect("PUNCT", "]")
                expr = IndexAccess(expr, idx, span=expr.span)
            else:
                break
        return expr

    def _lower_method(self, obj: Expr, m: str, args: list[Expr], sp: SourceSpan) -> Expr:
        if m == "push_back" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.LIST_PUSH, [obj, args[0]], span=sp)
        if m == "size" and not args:
            return PendingLen(obj, sp)
        if m == "at" and len(args) == 1:
            return IndexAccess(obj, args[0], span=sp)
        if m == "find" and len(args) == 1:
            return _FindPendingExpr("map_or_str", obj, args[0], sp)
        if m == "erase" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_REMOVE, [obj, args[0]], span=sp)
        if m in ("begin", "end") and not args:
            return _IterEndMarker(obj, m, sp)
        raise UnsupportedFeatureError(f"Unsupported C++ method '.{m}()'", sp)

    def _parse_arg_list(self) -> list[Expr]:
        args: list[Expr] = []
        while not self.ts.at("PUNCT", ")"):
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
            if tok.value == "INT64_MIN":
                self.ts.advance()
                return IntLit(-9223372036854775808, span=sp)
            if tok.value == "static_cast":
                self.ts.advance()
                self.ts.expect("OP", "<")
                target_ty = self._parse_type()
                self._expect_gt()
                self.ts.expect("PUNCT", "(")
                inner = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                if target_ty == INT_TYPE:
                    if isinstance(inner, BuiltinExpr) and inner.op in (
                        BuiltinKind.FLOOR, BuiltinKind.CEIL, BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN
                    ):
                        return inner
                    if isinstance(inner, PendingLen):
                        return inner
                    return BuiltinExpr(BuiltinKind.TO_INT, [inner], span=sp)
                if target_ty == FLOAT_TYPE:
                    return BuiltinExpr(BuiltinKind.TO_FLOAT, [inner], span=sp)
                return inner

            # Qualified names `std::...`
            if self.ts.peek(1).value == "::":
                qname = self._parse_qualified_name()
                if qname == "std::string::npos":
                    return VarExpr("std::string::npos", span=sp)
                if qname in ("std::vector", "std::map"):
                    self.ts.expect("OP", "<")
                    if qname == "std::vector":
                        el = self._parse_type()
                        self._expect_gt()
                        self.ts.expect("PUNCT", "{")
                        elems = self._parse_brace_exprs()
                        return ListLit(elems, explicit_elem_type=el, span=sp)
                    k = self._parse_type()
                    self.ts.expect("PUNCT", ",")
                    v = self._parse_type()
                    self._expect_gt()
                    self.ts.expect("PUNCT", "{")
                    entries: list[tuple[Expr, Expr]] = []
                    while not self.ts.at("PUNCT", "}"):
                        self.ts.expect("PUNCT", "{")
                        ke = self._parse_expr()
                        self.ts.expect("PUNCT", ",")
                        ve = self._parse_expr()
                        self.ts.expect("PUNCT", "}")
                        entries.append((ke, ve))
                        if not self.ts.match("PUNCT", ","):
                            break
                    self.ts.expect("PUNCT", "}")
                    return MapLit(entries, explicit_key_type=k, explicit_val_type=v, span=sp)
                if qname == "std::string":
                    self.ts.expect("PUNCT", "(")
                    args = self._parse_arg_list()
                    if not args:
                        return StrLit("", span=sp)
                    if len(args) == 1:
                        return args[0]
                    if len(args) == 2 and isinstance(args[0], IntLit) and args[0].value == 1:
                        raise UnsupportedFeatureError("std::string(1, c) outside char_at is not supported", sp)
                self.ts.expect("PUNCT", "(")
                args = self._parse_arg_list()
                if qname == "std::find" and len(args) == 3 and isinstance(args[0], _IterEndMarker):
                    return _FindPendingExpr("vec", args[0].obj, args[2], sp)
                if qname in ("std::abs", "std::fabs") and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.ABS, args, span=sp)
                if qname == "std::min" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
                if qname == "std::max" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
                if qname == "std::sqrt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.SQRT, args, span=sp)
                if qname == "std::floor" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.FLOOR, args, span=sp)
                if qname == "std::ceil" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.CEIL, args, span=sp)
                if qname == "std::stoll" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)
                if qname == "std::stod" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_FLOAT, args, span=sp)
                if qname == "std::to_string" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)
                raise UnsupportedFeatureError(f"Unsupported C++ call '{qname}'", sp)

            ident = self.ts.advance().value
            if ident == "int64_t" and self.ts.match("PUNCT", "("):
                args = self._parse_arg_list()
                if len(args) == 1 and isinstance(args[0], IntLit):
                    return args[0]
                if len(args) == 1 and isinstance(args[0], UnaryOp) and args[0].op == UnaryOpKind.NEG and isinstance(args[0].operand, IntLit):
                    return IntLit(-args[0].operand.value, span=sp)
                return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)

            if ident in self.struct_names and self.ts.match("PUNCT", "{"):
                vals = self._parse_brace_exprs()
                fnames = self.struct_fields[ident]
                if len(vals) != len(fnames):
                    raise ParseError(f"Struct '{ident}' expects {len(fnames)} fields, got {len(vals)}", sp)
                return StructLit(ident, list(zip(fnames, vals)), span=sp)

            if self.ts.match("PUNCT", "("):
                args = self._parse_arg_list()
                helper_map = {
                    "_pg_fdiv": (BinOpKind.FLOOR_DIV, None),
                    "_pg_fmt": (None, BuiltinKind.TO_STR),
                    "_pg_upper": (None, BuiltinKind.STR_UPPER),
                    "_pg_lower": (None, BuiltinKind.STR_LOWER),
                    "_pg_trim": (None, BuiltinKind.STR_TRIM),
                    "_pg_split": (None, BuiltinKind.STR_SPLIT),
                    "_pg_join": (None, BuiltinKind.STR_JOIN),
                    "_pg_replace": (None, BuiltinKind.STR_REPLACE),
                    "_pg_substr": (None, BuiltinKind.STR_SUBSTR),
                    "_pg_char_at": (None, BuiltinKind.STR_CHAR_AT),
                    "_pg_slice": (None, BuiltinKind.LIST_SLICE),
                    "_pg_pop": (None, BuiltinKind.LIST_POP),
                    "_pg_map_keys": (None, BuiltinKind.MAP_KEYS),
                    "_pg_map_get_or": (None, BuiltinKind.MAP_GET_OR),
                }
                if ident in helper_map:
                    bop, bkind = helper_map[ident]
                    if bop is not None:
                        return BinOp(bop, args[0], args[1], span=sp)
                    assert bkind is not None
                    return BuiltinExpr(bkind, args, span=sp)
                return CallExpr(ident, args, span=sp)

            return VarExpr(ident, span=sp)

        if self.ts.match("PUNCT", "("):
            inner = self._parse_expr()
            if self.ts.match("PUNCT", "?"):
                # Recognize CppBackend's `((idx >= 0 && idx < s.size()) ? std::string(1, s[idx]) : std::string())` for STR_CHAR_AT
                self.ts.expect("IDENT", "std")
                self.ts.expect("OP", "::")
                self.ts.expect("IDENT", "string")
                self.ts.expect("PUNCT", "(")
                self.ts.expect("INT", "1")
                self.ts.expect("PUNCT", ",")
                char_idx_expr = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                self.ts.expect("PUNCT", ":")
                pdepth = 0
                while not (pdepth == 0 and self.ts.at("PUNCT", ")")) and not self.ts.at("EOF"):
                    tk = self.ts.advance()
                    if tk.kind == "PUNCT" and tk.value == "(":
                        pdepth += 1
                    elif tk.kind == "PUNCT" and tk.value == ")":
                        pdepth -= 1
                self.ts.expect("PUNCT", ")")
                if isinstance(char_idx_expr, IndexAccess):
                    return BuiltinExpr(BuiltinKind.STR_CHAR_AT, [char_idx_expr.obj, char_idx_expr.index], span=sp)
                raise UnsupportedFeatureError("Ternary '?:' is not supported", sp)
            self.ts.expect("PUNCT", ")")
            return inner

        raise ParseError(f"Unexpected C++ token {tok.kind}({tok.value!r})", sp)

    def _parse_brace_exprs(self) -> list[Expr]:
        out: list[Expr] = []
        while not self.ts.at("PUNCT", "}"):
            out.append(self._parse_expr())
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", "}")
        return out


_CPP_DIV_SENTINEL = BinOpKind.IDIV


class _CppDivExpr(BinOp):
    def __init__(self, left: Expr, right: Expr, span: SourceSpan) -> None:
        super().__init__(BinOpKind.IDIV, left, right, span=span)


class _IterEndMarker(Expr):
    def __init__(self, obj: Expr, kind: str, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.kind = kind


class _FindPendingExpr(Expr):
    def __init__(self, kind: str, obj: Expr, arg: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.kind = kind
        self.obj = obj
        self.arg = arg


def _resolve_cpp_div_and_finds(prog: Program) -> Program:
    struct_fields = {s.name: {f.name: f.ty for f in s.fields} for s in prog.structs}
    func_rets = {f.name: f.return_type for f in prog.functions}

    def infer_t(e: Expr, env: dict[str, IRType]) -> IRType | None:
        if isinstance(e, IntLit):
            return INT_TYPE
        if isinstance(e, FloatLit):
            return FLOAT_TYPE
        if isinstance(e, BoolLit):
            return BOOL_TYPE
        if isinstance(e, StrLit):
            return STR_TYPE
        if isinstance(e, VarExpr):
            return env.get(e.name)
        if isinstance(e, StructLit):
            return StructType(e.struct_name)
        if isinstance(e, ListLit):
            if e.explicit_elem_type:
                return ListType(e.explicit_elem_type)
        if isinstance(e, MapLit):
            if e.explicit_key_type and e.explicit_val_type:
                return MapType(e.explicit_key_type, e.explicit_val_type)
        if isinstance(e, FieldAccess):
            ot = infer_t(e.obj, env)
            if isinstance(ot, StructType):
                return struct_fields.get(ot.name, {}).get(e.field_name)
        if isinstance(e, IndexAccess):
            ot = infer_t(e.obj, env)
            if isinstance(ot, ListType):
                return ot.elem
            if isinstance(ot, MapType):
                return ot.val
        if isinstance(e, CallExpr):
            return func_rets.get(e.func)
        if isinstance(e, _CppDivExpr):
            lt = infer_t(e.left, env)
            rt = infer_t(e.right, env)
            if lt == FLOAT_TYPE or rt == FLOAT_TYPE:
                return FLOAT_TYPE
            return INT_TYPE
        if isinstance(e, BinOp):
            lt = infer_t(e.left, env)
            rt = infer_t(e.right, env)
            if lt == FLOAT_TYPE or rt == FLOAT_TYPE:
                return FLOAT_TYPE
            return lt or rt
        if isinstance(e, BuiltinExpr):
            if e.op in (BuiltinKind.SQRT, BuiltinKind.TO_FLOAT):
                return FLOAT_TYPE
            if e.op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN, BuiltinKind.TO_INT, BuiltinKind.FLOOR, BuiltinKind.CEIL):
                return INT_TYPE
        return None

    def fix_e(e: Expr, env: dict[str, IRType]) -> Expr:
        if isinstance(e, ListLit):
            e.elems = [fix_e(x, env) for x in e.elems]
        elif isinstance(e, MapLit):
            e.entries = [(fix_e(k, env), fix_e(v, env)) for k, v in e.entries]
        elif isinstance(e, StructLit):
            e.fields = [(k, fix_e(v, env)) for k, v in e.fields]
        elif isinstance(e, FieldAccess):
            e.obj = fix_e(e.obj, env)
        elif isinstance(e, IndexAccess):
            e.obj = fix_e(e.obj, env)
            e.index = fix_e(e.index, env)
        elif isinstance(e, UnaryOp):
            e.operand = fix_e(e.operand, env)
            if isinstance(e.operand, BuiltinExpr) and e.operand.op in (BuiltinKind.MAP_HAS, BuiltinKind.STR_CONTAINS, BuiltinKind.LIST_CONTAINS):
                pass
        elif isinstance(e, _CppDivExpr):
            e.left = fix_e(e.left, env)
            e.right = fix_e(e.right, env)
            if infer_t(e.left, env) == FLOAT_TYPE or infer_t(e.right, env) == FLOAT_TYPE:
                return BinOp(BinOpKind.FDIV, e.left, e.right, span=e.span)
            return BinOp(BinOpKind.IDIV, e.left, e.right, span=e.span)
        elif isinstance(e, BinOp):
            e.left = fix_e(e.left, env)
            e.right = fix_e(e.right, env)
        elif isinstance(e, CallExpr):
            e.args = [fix_e(a, env) for a in e.args]
        elif isinstance(e, BuiltinExpr):
            e.args = [fix_e(a, env) for a in e.args]
            # Fix map_or_str find
            if e.op in (BuiltinKind.MAP_HAS, BuiltinKind.STR_CONTAINS) and len(e.args) == 2:
                if infer_t(e.args[0], env) == STR_TYPE:
                    return BuiltinExpr(BuiltinKind.STR_CONTAINS, e.args, span=e.span)
                return BuiltinExpr(BuiltinKind.MAP_HAS, e.args, span=e.span)
        return e

    def fix_s(stmts: list[Stmt], env: dict[str, IRType]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                st.init = fix_e(st.init, env)
                ty = st.ty or infer_t(st.init, env)
                if ty:
                    env[st.name] = ty
            elif isinstance(st, (AssignStmt, AugAssignStmt)):
                st.value = fix_e(st.value, env)
            elif isinstance(st, IfStmt):
                st.cond = fix_e(st.cond, env)
                fix_s(st.then_body, dict(env))
                fix_s(st.else_body, dict(env))
            elif isinstance(st, WhileStmt):
                st.cond = fix_e(st.cond, env)
                fix_s(st.body, dict(env))
            elif isinstance(st, ForRangeStmt):
                st.start = fix_e(st.start, env)
                st.end = fix_e(st.end, env)
                if st.step:
                    st.step = fix_e(st.step, env)
                sub = dict(env)
                sub[st.var] = INT_TYPE
                fix_s(st.body, sub)
            elif isinstance(st, ForEachStmt):
                st.iterable = fix_e(st.iterable, env)
                ity = infer_t(st.iterable, env)
                sub = dict(env)
                if isinstance(ity, ListType):
                    sub[st.var] = ity.elem
                elif isinstance(ity, MapType):
                    if st.key_var:
                        sub[st.key_var] = ity.key
                        sub[st.var] = ity.val
                    else:
                        sub[st.var] = ity.key
                fix_s(st.body, sub)
            elif isinstance(st, ReturnStmt) and st.value:
                st.value = fix_e(st.value, env)
            elif isinstance(st, ExprStmt):
                st.expr = fix_e(st.expr, env)
            elif isinstance(st, PrintStmt):
                st.args = [fix_e(a, env) for a in st.args]

    for fn in prog.functions:
        env = {p.name: p.ty for p in fn.params}
        fix_s(fn.body, env)
    return prog


def parse_cpp(source: str, filename: str = "<cpp>") -> Program:
    prog = CppFrontend(source, filename).parse()
    prog = resolve_poly_builtins(prog)
    return _resolve_cpp_div_and_finds(prog)
