"""C11 subset frontend -> Universal Typed IR."""

from __future__ import annotations

from frontends.lexer import Lexer, TokenStream
from frontends.poly import PendingLen, resolve_poly_builtins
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


class CFrontend:
    """Recursive-descent C11 parser -> Polyglot-IR."""

    def __init__(self, source: str, filename: str = "<c>") -> None:
        self.tokens = Lexer(
            source,
            filename,
            hash_comments=True,
            double_ops=(
                "==", "!=", "<=", ">=", "&&", "||", "->", "+=", "-=", "*=", "/=", "%=", "++", "--",
            ),
        ).tokenize()
        self.ts = TokenStream(self.tokens)
        self.filename = filename
        self.type_aliases: dict[str, IRType] = {}
        self.struct_names: set[str] = set()
        self.struct_fields: dict[str, list[str]] = {}
        self.vec_types: dict[str, ListType] = {}
        self.map_types: dict[str, MapType] = {}

    def parse(self) -> Program:
        structs: list[StructDef] = []
        functions: list[FuncDef] = []

        while not self.ts.at("EOF"):
            if self.ts.at("PUNCT", ";"):
                self.ts.advance()
                continue
            if self.ts.at("IDENT", "PG_FN") or (self.ts.at("IDENT", "static") and self.ts.peek(1).value == "inline"):
                self._skip_helper_fn()
                continue
            if self.ts.at("IDENT", "static"):
                self._skip_until_semi()
                continue
            if self.ts.at("IDENT", "typedef"):
                self._parse_typedef(structs)
                continue
            if self.ts.at("IDENT", "struct"):
                sdef = self._parse_struct_def()
                if sdef is not None:
                    structs.append(sdef)
                continue
            fn = self._parse_func_or_fwd()
            if fn is not None:
                functions.append(fn)

        prog = resolve_poly_builtins(Program(structs=structs, functions=functions))
        return _resolve_c_div(prog)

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

    def _skip_helper_fn(self) -> None:
        while not self.ts.at("PUNCT", "{") and not self.ts.at("PUNCT", ";") and not self.ts.at("EOF"):
            self.ts.advance()
        if self.ts.at("PUNCT", "{"):
            self._skip_braces()
        else:
            self.ts.match("PUNCT", ";")

    def _parse_typedef(self, structs: list[StructDef]) -> None:
        sp = self.ts.expect("IDENT", "typedef").span
        # `typedef const char* pg_str;`
        if self.ts.at("IDENT", "const") and self.ts.peek(1).value == "char":
            self._skip_until_semi()
            return
        # `typedef struct Name Name;`
        if self.ts.at("IDENT", "struct") and self.ts.peek(1).kind == "IDENT" and self.ts.peek(2).kind == "IDENT":
            self.ts.advance()
            sname = self.ts.advance().value
            alias = self.ts.advance().value
            self.ts.expect("PUNCT", ";")
            self.struct_names.add(sname)
            self.type_aliases[alias] = StructType(sname)
            return
        # `typedef struct [Name] { ... } Alias;`
        if self.ts.at("IDENT", "struct"):
            self.ts.advance()
            sname = self.ts.advance().value if self.ts.at("IDENT") else None
            self.ts.expect("PUNCT", "{")
            raw_fields: list[tuple[IRType, bool, str]] = []
            while not self.ts.at("PUNCT", "}"):
                fty = self._parse_type()
                is_ptr = self.ts.match("OP", "*") is not None
                fname = self.ts.expect("IDENT").value
                self.ts.expect("PUNCT", ";")
                raw_fields.append((fty, is_ptr, fname))
            self.ts.expect("PUNCT", "}")
            alias = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ";")
            # Detect Vec_<T> or Map_<K>_<V>
            if (
                len(raw_fields) == 3
                and raw_fields[0][1] and raw_fields[0][2] == "data"
                and raw_fields[1][2] == "len"
                and raw_fields[2][2] == "cap"
            ):
                lty = ListType(raw_fields[0][0])
                self.type_aliases[alias] = lty
                self.vec_types[alias] = lty
                return
            if (
                len(raw_fields) == 4
                and raw_fields[0][1] and raw_fields[0][2] == "keys"
                and raw_fields[1][1] and raw_fields[1][2] == "vals"
                and raw_fields[2][2] == "len"
                and raw_fields[3][2] == "cap"
            ):
                mty = MapType(raw_fields[0][0], raw_fields[1][0])
                self.type_aliases[alias] = mty
                self.map_types[alias] = mty
                return
            name = sname or alias
            fields = [Param(fn, ft, span=sp) for ft, _, fn in raw_fields if fn != "_dummy"]
            self.struct_names.add(name)
            self.struct_fields[name] = [f.name for f in fields]
            self.type_aliases[alias] = StructType(name)
            structs.append(StructDef(name, fields, span=sp))
            return
        raise UnsupportedFeatureError("Unsupported C typedef", sp)

    def _parse_struct_def(self) -> StructDef | None:
        sp = self.ts.expect("IDENT", "struct").span
        name = self.ts.expect("IDENT").value
        self.struct_names.add(name)
        if self.ts.match("PUNCT", ";"):
            return None
        self.ts.expect("PUNCT", "{")
        fields: list[Param] = []
        while not self.ts.at("PUNCT", "}"):
            fty = self._parse_type()
            fname = self.ts.expect("IDENT").value
            self.ts.expect("PUNCT", ";")
            if fname != "_dummy":
                fields.append(Param(fname, fty, span=sp))
        self.ts.expect("PUNCT", "}")
        self.ts.match("PUNCT", ";")
        self.struct_fields[name] = [f.name for f in fields]
        return StructDef(name, fields, span=sp)

    def _parse_type(self) -> IRType:
        self.ts.match("IDENT", "const")
        self.ts.match("IDENT", "struct")
        t = self.ts.expect("IDENT")
        if t.value in ("int64_t", "int", "long", "size_t"):
            return INT_TYPE
        if t.value in ("double", "float"):
            return FLOAT_TYPE
        if t.value == "bool":
            return BOOL_TYPE
        if t.value == "pg_str":
            return STR_TYPE
        if t.value == "char" and self.ts.at("OP", "*"):
            self.ts.advance()
            return STR_TYPE
        if t.value == "void":
            return VOID_TYPE
        if t.value in self.type_aliases:
            return self.type_aliases[t.value]
        if t.value in self.struct_names:
            return StructType(t.value)
        raise UnsupportedFeatureError(f"Unsupported C type '{t.value}'", t.span)

    def _parse_func_or_fwd(self) -> FuncDef | None:
        sp = self.ts.peek().span
        ret_ty = self._parse_type()
        name = self.ts.expect("IDENT").value
        self.ts.expect("PUNCT", "(")
        params: list[Param] = []
        if not (self.ts.at("IDENT", "void") and self.ts.peek(1).value == ")"):
            while not self.ts.at("PUNCT", ")"):
                is_const = self.ts.match("IDENT", "const") is not None
                pty = self._parse_type()
                is_ptr = self.ts.match("OP", "*") is not None
                pname = self.ts.expect("IDENT").value
                if is_ptr and not pty.is_compound():
                    raise UnsupportedFeatureError(
                        f"Raw primitive pointer parameter '{pname}' is unsupported; return values instead", sp
                    )
                mode = ParamMode.INOUT if (is_ptr and not is_const) else ParamMode.IN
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
            out.extend(self._parse_stmt())
        self.ts.expect("PUNCT", "}")
        return out

    def _looks_like_type_start(self) -> bool:
        t = self.ts.peek()
        if t.kind != "IDENT":
            return False
        if t.value in ("const", "struct", "int64_t", "int", "long", "double", "float", "bool", "pg_str", "size_t"):
            return True
        if t.value == "char" and self.ts.peek(1).value == "*":
            return True
        if t.value in self.type_aliases or t.value in self.struct_names:
            return True
        return False

    def _parse_stmt(self) -> list[Stmt]:
        tok = self.ts.peek()
        sp = tok.span

        # Ignore `(void)x;`
        if self.ts.at("PUNCT", "(") and self.ts.peek(1).value == "void" and self.ts.peek(2).value == ")":
            self._skip_until_semi()
            return []

        # Scoped block `{ ... }` (e.g. CBackend's ForEachStmt / Map AugAssignStmt)
        if self.ts.at("PUNCT", "{"):
            stmts = self._parse_block()
            # Pattern 1: CBackend ForEachStmt: `{ const Vec_T* __pg_t0 = &iter; for (int64_t __pg_t1 = 0; __pg_t1 < __pg_t0->len; __pg_t1++) { ... } }`
            if (
                len(stmts) == 2
                and isinstance(stmts[0], VarDecl)
                and stmts[0].name.startswith("__pg_t")
                and isinstance(stmts[1], ForRangeStmt)
                and stmts[1].var.startswith("__pg_t")
            ):
                it_expr = stmts[0].init
                fbody = stmts[1].body
                if fbody and isinstance(fbody[0], VarDecl):
                    # Map with key + val vs single var
                    if (
                        len(fbody) >= 2
                        and isinstance(fbody[1], VarDecl)
                        and isinstance(fbody[0].init, _MapIterKeyAccess)
                        and isinstance(fbody[1].init, _MapIterValAccess)
                    ):
                        return [ForEachStmt(fbody[1].name, fbody[0].name, it_expr, fbody[2:], span=sp)]
                    if isinstance(fbody[0].init, (_MapIterKeyAccess, _VecIterAccess)):
                        return [ForEachStmt(fbody[0].name, None, it_expr, fbody[1:], span=sp)]
            # Pattern 2: CBackend Map AugAssignStmt `{ T* __pg_t0 = Map_..._get_mut(&m, k); *__pg_t0 op= rhs; }`
            if (
                len(stmts) == 2
                and isinstance(stmts[0], VarDecl)
                and isinstance(stmts[0].init, _MapGetMutCall)
                and isinstance(stmts[1], AugAssignStmt)
            ):
                mg = stmts[0].init
                return [AugAssignStmt(IndexLValue(self._expr_to_lvalue(mg.obj), mg.key, span=sp), stmts[1].op, stmts[1].value, span=sp)]
            return stmts

        if tok.kind == "IDENT":
            kw = tok.value
            if kw in ("goto", "switch", "union"):
                raise UnsupportedFeatureError(f"Unsupported C keyword '{kw}'", sp)
            if kw == "if":
                return [self._parse_if()]
            if kw == "while":
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                cond = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                return [WhileStmt(cond, self._parse_block(), span=sp)]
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

        if self._looks_like_type_start():
            ty = self._parse_type()
            self.ts.match("OP", "*")
            name = self.ts.expect("IDENT").value
            self.ts.expect("OP", "=")
            init = self._parse_expr()
            self.ts.expect("PUNCT", ";")
            return [VarDecl(name, ty, init, span=sp)]

        expr = self._parse_expr()
        if isinstance(expr, CallExpr) and expr.func == "_pg_cleanup":
            self.ts.expect("PUNCT", ";")
            return []

        if self.ts.match("OP", "="):
            rhs = self._parse_expr()
            self.ts.expect("PUNCT", ";")
            return [AssignStmt(self._expr_to_lvalue(expr), rhs, span=sp)]
        for aug, bop in (("+=", BinOpKind.ADD), ("-=", BinOpKind.SUB), ("*=", BinOpKind.MUL), ("/=", BinOpKind.IDIV), ("%=", BinOpKind.MOD)):
            if self.ts.match("OP", aug):
                rhs = self._parse_expr()
                self.ts.expect("PUNCT", ";")
                return [AugAssignStmt(self._expr_to_lvalue(expr), bop, rhs, span=sp)]
        if self.ts.match("OP", "++"):
            self.ts.expect("PUNCT", ";")
            return [AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.ADD, IntLit(1, span=sp), span=sp)]
        if self.ts.match("OP", "--"):
            self.ts.expect("PUNCT", ";")
            return [AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.SUB, IntLit(1, span=sp), span=sp)]

        self.ts.expect("PUNCT", ";")
        if isinstance(expr, _PrintfExpr):
            unwrapped = [
                a.args[0] if isinstance(a, BuiltinExpr) and a.op == BuiltinKind.TO_STR else a
                for a in expr.args
            ]
            return [PrintStmt(unwrapped, span=sp)]
        if isinstance(expr, _MapSetCall):
            return [AssignStmt(IndexLValue(self._expr_to_lvalue(expr.obj), expr.key, span=sp), expr.val, span=sp)]
        return [ExprStmt(expr, span=sp)]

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
        if self._looks_like_type_start():
            self._parse_type()
        var = self.ts.expect("IDENT").value
        self.ts.expect("OP", "=")
        start = self._parse_expr()
        step_expr: Expr | None = None
        end_from_decl: Expr | None = None
        step_var: str | None = None
        if self.ts.match("PUNCT", ","):
            self.ts.expect("IDENT")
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
            raise UnsupportedFeatureError("Unsupported C for-loop update", self.ts.peek().span)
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
        raise ParseError("Invalid C assignment target", expr.span)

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
            # Recognize `strstr(s, sub) != NULL`
            if isinstance(left, _StrstrPendingExpr) and isinstance(right, _NullExpr):
                res = BuiltinExpr(BuiltinKind.STR_CONTAINS, [left.s, left.sub], span=op.span)
                return res if op.value == "!=" else UnaryOp(UnaryOpKind.NOT, res, span=op.span)
            # Recognize `_pg_str_cmp(a, b) op 0` handled in _parse_rel; here handle `==`
            left = BinOp(BinOpKind.EQ if op.value == "==" else BinOpKind.NE, left, right, span=op.span)
        return left

    def _parse_rel(self) -> Expr:
        left = self._parse_add()
        while self.ts.at("OP") and self.ts.peek().value in ("<", "<=", ">", ">="):
            op = self.ts.advance()
            right = self._parse_add()
            kind = {"<": BinOpKind.LT, "<=": BinOpKind.LE, ">": BinOpKind.GT, ">=": BinOpKind.GE}[op.value]
            if isinstance(left, _StrCmpPendingExpr) and isinstance(right, IntLit) and right.value == 0:
                left = BinOp(kind, left.a, left.b, span=op.span)
            else:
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
            if op.value == "/":
                left = _CDivExpr(left, right, op.span)
            else:
                kind = BinOpKind.MUL if op.value == "*" else BinOpKind.MOD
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
        if self.ts.match("OP", "&") or self.ts.match("OP", "*"):
            return self._parse_unary()
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self.ts.match("PUNCT", ".") or self.ts.match("OP", "->"):
                member = self.ts.expect("IDENT")
                if member.value == "len":
                    expr = PendingLen(expr, member.span)
                elif member.value in ("keys", "vals", "data"):
                    # Keep marker for `->keys[...]`, `->vals[...]`, `->data[...]`
                    expr = _CFieldMarker(expr, member.value, member.span)
                else:
                    expr = FieldAccess(expr, member.value, span=member.span)
            elif self.ts.match("PUNCT", "["):
                idx = self._parse_expr()
                self.ts.expect("PUNCT", "]")
                if isinstance(expr, _CArrayLit) and len(expr.elems) == 1:
                    expr = expr.elems[0]
                elif isinstance(expr, _CFieldMarker):
                    if expr.field == "keys":
                        expr = _MapIterKeyAccess(expr.obj, idx, expr.span)
                    elif expr.field == "vals":
                        expr = _MapIterValAccess(expr.obj, idx, expr.span)
                    elif expr.field == "data":
                        if isinstance(expr.obj, VarExpr) and expr.obj.name.startswith("__pg_t"):
                            expr = _VecIterAccess(expr.obj, idx, expr.span)
                        else:
                            expr = IndexAccess(expr.obj, idx, span=expr.span)
                else:
                    expr = IndexAccess(expr, idx, span=expr.span)
            else:
                break
        return expr

    def _parse_arg_list(self) -> list[Expr]:
        args: list[Expr] = []
        while not self.ts.at("PUNCT", ")"):
            args.append(self._parse_expr())
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", ")")
        return args

    def _is_c_cast_ahead(self) -> bool:
        if not self.ts.at("PUNCT", "("):
            return False
        t1 = self.ts.peek(1)
        if t1.kind != "IDENT":
            return False
        return (
            t1.value in ("int64_t", "double", "bool", "pg_str", "void", "const", "struct")
            or t1.value in self.type_aliases
            or t1.value in self.struct_names
        )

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
            if tok.value == "NULL":
                self.ts.advance()
                return _NullExpr(sp)
            if tok.value == "INT64_MIN":
                self.ts.advance()
                return IntLit(-9223372036854775808, span=sp)
            if tok.value == "INT64_C":
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                val = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                return val

            ident = self.ts.advance().value
            if self.ts.match("PUNCT", "("):
                args = self._parse_arg_list()
                return self._lower_c_call(ident, args, sp)
            return VarExpr(ident, span=sp)

        if self._is_c_cast_ahead():
            self.ts.expect("PUNCT", "(")
            cast_ty = self._parse_type()
            is_ptr = self.ts.match("OP", "*") is not None
            # Check C11 array compound literal `(T[]){ e0, ... }` or `(T[1]){ val }`
            is_arr = False
            if self.ts.match("PUNCT", "["):
                while not self.ts.at("PUNCT", "]") and not self.ts.at("EOF"):
                    self.ts.advance()
                self.ts.expect("PUNCT", "]")
                is_arr = True
            self.ts.expect("PUNCT", ")")
            if self.ts.at("PUNCT", "{"):
                if is_arr:
                    self.ts.expect("PUNCT", "{")
                    elems: list[Expr] = []
                    while not self.ts.at("PUNCT", "}"):
                        elems.append(self._parse_expr())
                        if not self.ts.match("PUNCT", ","):
                            break
                    self.ts.expect("PUNCT", "}")
                    if self.ts.match("PUNCT", "["):
                        # `(T[1]){ val }[0]` wrapper emitted by CBackend -> unwrap to `val`
                        self._parse_expr()
                        self.ts.expect("PUNCT", "]")
                        return elems[0]
                    return _CArrayLit(elems, cast_ty, sp)
                # Struct compound literal `(Point){ .x = 1, .y = 2 }`
                if isinstance(cast_ty, StructType):
                    self.ts.expect("PUNCT", "{")
                    fields: list[tuple[str, Expr]] = []
                    pos_vals: list[Expr] = []
                    while not self.ts.at("PUNCT", "}"):
                        if self.ts.match("PUNCT", "."):
                            fname = self.ts.expect("IDENT").value
                            self.ts.expect("OP", "=")
                            fields.append((fname, self._parse_expr()))
                        else:
                            pos_vals.append(self._parse_expr())
                        if not self.ts.match("PUNCT", ","):
                            break
                    self.ts.expect("PUNCT", "}")
                    if pos_vals and not fields:
                        fnames = self.struct_fields[cast_ty.name]
                        fields = list(zip(fnames, pos_vals))
                    return StructLit(cast_ty.name, fields, span=sp)

            # Regular C cast `(int64_t)x` / `(double)x`
            operand = self._parse_unary()
            if cast_ty == INT_TYPE:
                if isinstance(operand, BuiltinExpr) and operand.op in (BuiltinKind.FLOOR, BuiltinKind.CEIL, BuiltinKind.STR_LEN):
                    return operand
                if isinstance(operand, PendingLen):
                    return operand
                return BuiltinExpr(BuiltinKind.TO_INT, [operand], span=sp)
            if cast_ty == FLOAT_TYPE:
                return BuiltinExpr(BuiltinKind.TO_FLOAT, [operand], span=sp)
            return operand

        if self.ts.match("PUNCT", "("):
            inner = self._parse_expr()
            self.ts.expect("PUNCT", ")")
            return inner

        raise ParseError(f"Unexpected C token {tok.kind}({tok.value!r})", sp)

    def _lower_c_call(self, name: str, args: list[Expr], sp: SourceSpan) -> Expr:
        # Check Vec_<T>_* / Map_<K>_<V>_* / <Struct>_* methods
        for vname, lty in self.vec_types.items():
            prefix = f"{vname}_"
            if name.startswith(prefix):
                op = name[len(prefix) :]
                if op == "new" and not args:
                    return ListLit([], explicit_elem_type=lty.elem, span=sp)
                if op == "from" and len(args) == 2 and isinstance(args[0], _CArrayLit):
                    return ListLit(args[0].elems, explicit_elem_type=lty.elem, span=sp)
                if op == "push" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.LIST_PUSH, args, span=sp)
                if op == "pop" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.LIST_POP, args, span=sp)
                if op == "clone" and len(args) == 1:
                    return args[0]
                if op == "eq" and len(args) == 2:
                    return BinOp(BinOpKind.EQ, args[0], args[1], span=sp)
                if op == "contains" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.LIST_CONTAINS, args, span=sp)
                if op == "slice" and len(args) == 3:
                    return BuiltinExpr(BuiltinKind.LIST_SLICE, args, span=sp)
                if op == "fmt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)

        for mname, mty in self.map_types.items():
            prefix = f"{mname}_"
            if name.startswith(prefix):
                op = name[len(prefix) :]
                if op == "new" and not args:
                    return MapLit([], explicit_key_type=mty.key, explicit_val_type=mty.val, span=sp)
                if op == "from" and len(args) == 3 and isinstance(args[0], _CArrayLit) and isinstance(args[1], _CArrayLit):
                    return MapLit(list(zip(args[0].elems, args[1].elems)), explicit_key_type=mty.key, explicit_val_type=mty.val, span=sp)
                if op == "set" and len(args) == 3:
                    return _MapSetCall(args[0], args[1], args[2], sp)
                if op == "has" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MAP_HAS, args, span=sp)
                if op == "get" and len(args) == 2:
                    return IndexAccess(args[0], args[1], span=sp)
                if op == "get_mut" and len(args) == 2:
                    return _MapGetMutCall(args[0], args[1], sp)
                if op == "get_or" and len(args) == 3:
                    return BuiltinExpr(BuiltinKind.MAP_GET_OR, args, span=sp)
                if op == "remove" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MAP_REMOVE, args, span=sp)
                if op == "keys" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.MAP_KEYS, args, span=sp)
                if op == "clone" and len(args) == 1:
                    return args[0]
                if op == "eq" and len(args) == 2:
                    return BinOp(BinOpKind.EQ, args[0], args[1], span=sp)
                if op == "fmt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)

        for sname in self.struct_names:
            prefix = f"{sname}_"
            if name.startswith(prefix):
                op = name[len(prefix) :]
                if op == "clone" and len(args) == 1:
                    return args[0]
                if op == "eq" and len(args) == 2:
                    return BinOp(BinOpKind.EQ, args[0], args[1], span=sp)
                if op == "fmt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)

        # Standard & runtime helpers
        if name == "printf":
            if not args or not isinstance(args[0], StrLit):
                raise UnsupportedFeatureError("printf requires literal format string", sp)
            fmt = args[0].value
            pargs = args[1:]
            if not pargs:
                clean = fmt[:-1] if fmt.endswith("\n") else fmt
                return _PrintfExpr([StrLit(clean, span=sp)] if clean else [], sp)
            # Check if CBackend-style "%s %s\n"
            stripped = fmt.rstrip("\n").replace("%s", "").strip()
            if not stripped:
                return _PrintfExpr(pargs, sp)
            # Hand-written printf("sum=%lld\n", x)
            import re
            parts = re.split(r"%(?:lld|ld|d|f|g|s)", fmt.rstrip("\n"))
            out_args: list[Expr] = []
            for idx, p in enumerate(parts):
                ps = p.strip()
                if ps:
                    out_args.append(StrLit(ps, span=sp))
                if idx < len(pargs):
                    out_args.append(pargs[idx])
            return _PrintfExpr(out_args, sp)

        if name == "_pg_fdiv" and len(args) == 2:
            return BinOp(BinOpKind.FLOOR_DIV, args[0], args[1], span=sp)
        if name == "_pg_str_cat" and len(args) == 2:
            return BinOp(BinOpKind.ADD, args[0], args[1], span=sp)
        if name == "_pg_str_eq" and len(args) == 2:
            return BinOp(BinOpKind.EQ, args[0], args[1], span=sp)
        if name == "_pg_str_cmp" and len(args) == 2:
            return _StrCmpPendingExpr(args[0], args[1], sp)
        if name == "strstr" and len(args) == 2:
            return _StrstrPendingExpr(args[0], args[1], sp)
        if name == "strlen" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_LEN, args, span=sp)
        if name == "_pg_str_substr" and len(args) == 3:
            return BuiltinExpr(BuiltinKind.STR_SUBSTR, args, span=sp)
        if name == "_pg_str_upper" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_UPPER, args, span=sp)
        if name == "_pg_str_lower" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_LOWER, args, span=sp)
        if name == "_pg_str_trim" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_TRIM, args, span=sp)
        if name == "_pg_str_split" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_SPLIT, args, span=sp)
        if name == "_pg_str_join" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_JOIN, args, span=sp)
        if name == "_pg_str_replace" and len(args) == 3:
            return BuiltinExpr(BuiltinKind.STR_REPLACE, args, span=sp)
        if name == "_pg_str_char_at" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_CHAR_AT, args, span=sp)
        if name in ("_pg_fmt_int", "_pg_fmt_float", "_pg_fmt_bool", "_pg_fmt_str") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)
        if name in ("_pg_abs_int", "fabs", "abs") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.ABS, args, span=sp)
        if name in ("_pg_min_int", "_pg_min_float") and len(args) == 2:
            return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
        if name in ("_pg_max_int", "_pg_max_float") and len(args) == 2:
            return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
        if name == "sqrt" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.SQRT, args, span=sp)
        if name == "floor" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.FLOOR, args, span=sp)
        if name == "ceil" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.CEIL, args, span=sp)
        if name == "strtoll" and len(args) >= 1:
            return BuiltinExpr(BuiltinKind.TO_INT, [args[0]], span=sp)
        if name == "strtod" and len(args) >= 1:
            return BuiltinExpr(BuiltinKind.TO_FLOAT, [args[0]], span=sp)

        return CallExpr(name, args, span=sp)


class _CArrayLit(Expr):
    def __init__(self, elems: list[Expr], elem_ty: IRType, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.elems = elems
        self.elem_ty = elem_ty


class _CFieldMarker(Expr):
    def __init__(self, obj: Expr, field: str, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.field = field


class _MapIterKeyAccess(Expr):
    def __init__(self, obj: Expr, idx: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.idx = idx


class _MapIterValAccess(Expr):
    def __init__(self, obj: Expr, idx: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.idx = idx


class _VecIterAccess(Expr):
    def __init__(self, obj: Expr, idx: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.idx = idx


class _MapSetCall(Expr):
    def __init__(self, obj: Expr, key: Expr, val: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key
        self.val = val


class _MapGetMutCall(Expr):
    def __init__(self, obj: Expr, key: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key


class _PrintfExpr(Expr):
    def __init__(self, args: list[Expr], span: SourceSpan) -> None:
        super().__init__(span=span)
        self.args = args


class _NullExpr(Expr):
    def __init__(self, span: SourceSpan) -> None:
        super().__init__(span=span)


class _StrstrPendingExpr(Expr):
    def __init__(self, s: Expr, sub: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.s = s
        self.sub = sub


class _StrCmpPendingExpr(Expr):
    def __init__(self, a: Expr, b: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.a = a
        self.b = b


class _CDivExpr(BinOp):
    def __init__(self, left: Expr, right: Expr, span: SourceSpan) -> None:
        super().__init__(BinOpKind.IDIV, left, right, span=span)


def _resolve_c_div(prog: Program) -> Program:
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
        if isinstance(e, ListLit) and e.explicit_elem_type:
            return ListType(e.explicit_elem_type)
        if isinstance(e, MapLit) and e.explicit_key_type and e.explicit_val_type:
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
        if isinstance(e, _CDivExpr):
            lt = infer_t(e.left, env)
            rt = infer_t(e.right, env)
            return FLOAT_TYPE if (lt == FLOAT_TYPE or rt == FLOAT_TYPE) else INT_TYPE
        if isinstance(e, BinOp):
            lt = infer_t(e.left, env)
            rt = infer_t(e.right, env)
            return FLOAT_TYPE if (lt == FLOAT_TYPE or rt == FLOAT_TYPE) else (lt or rt)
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
        elif isinstance(e, _CDivExpr):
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


def parse_c(source: str, filename: str = "<c>") -> Program:
    return CFrontend(source, filename).parse()
