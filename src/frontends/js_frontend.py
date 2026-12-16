"""JavaScript (ES2022 subset) frontend -> Universal Typed IR with call-site type inference."""

from __future__ import annotations

from frontends.lexer import Lexer, Token, TokenStream
from frontends.poly import PendingContains, PendingLen, PendingSlice, resolve_poly_builtins
from ir.errors import ParseError, SourceSpan, TypeCheckError, UnsupportedFeatureError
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


_RUNTIME_HELPERS = {"_pgClone", "_pgEq", "_pgSortedKeys", "_pgFloorDiv", "_pgToInt", "_pgFmt"}
_UNSUPPORTED_JS_KEYWORDS = {"async", "await", "yield", "try", "catch", "throw", "switch", "with", "eval"}


class _PlaceholderType(IRType):
    """Sentinel for unannotated JS parameters/fields prior to call-site inference."""

    def __init__(self, label: str) -> None:
        self.label = label

    def __str__(self) -> str:
        return f"<untyped:{self.label}>"


class JSFrontend:
    """Recursive-descent JS parser + interprocedural type inference -> Polyglot-IR."""

    def __init__(self, source: str, filename: str = "<js>") -> None:
        self.tokens = Lexer(
            source,
            filename,
            single_quote_strings=True,
            triple_ops=("===", "!=="),
            double_ops=(
                "==", "!=", "<=", ">=", "&&", "||", "=>", "+=", "-=", "*=", "/=", "%=", "++", "--",
            ),
        ).tokenize()
        self.ts = TokenStream(self.tokens)
        self.filename = filename
        self.struct_fields: dict[str, list[str]] = {}
        self.struct_field_types: dict[str, dict[str, IRType]] = {}

    def parse(self) -> Program:
        structs: list[StructDef] = []
        functions: list[FuncDef] = []
        top_stmts: list[Stmt] = []

        while not self.ts.at("EOF"):
            if self.ts.at("STR") and self.ts.peek().value == "use strict":
                self.ts.advance()
                self.ts.match("PUNCT", ";")
                continue
            if self.ts.at("PUNCT", ";"):
                self.ts.advance()
                continue
            if self.ts.at("IDENT", "class"):
                sdef = self._parse_class()
                structs.append(sdef)
                continue
            if self.ts.at("IDENT", "function"):
                fn = self._parse_function()
                if fn is not None:
                    functions.append(fn)
                continue
            st = self._parse_stmt()
            if st is not None:
                top_stmts.append(st)

        # Ignore trailing `main();` if `main` function already exists
        if top_stmts and any(f.name == "main" for f in functions):
            filtered = [
                st
                for st in top_stmts
                if not (
                    isinstance(st, ExprStmt)
                    and isinstance(st.expr, CallExpr)
                    and st.expr.func == "main"
                    and not st.expr.args
                )
            ]
            if filtered:
                raise ParseError("Cannot mix top-level statements and function main()", filtered[0].span)
        elif top_stmts:
            functions.append(FuncDef("main", [], VOID_TYPE, top_stmts))

        prog = Program(structs=structs, functions=functions)
        prog = self._infer_js_types(prog)
        return resolve_poly_builtins(prog)

    def _parse_type_ann(self) -> IRType:
        t = self.ts.expect("IDENT")
        if t.value in ("int", "i64", "number"):
            return INT_TYPE if t.value != "number" else FLOAT_TYPE
        if t.value in ("float", "f64"):
            return FLOAT_TYPE
        if t.value in ("bool", "boolean"):
            return BOOL_TYPE
        if t.value in ("str", "string"):
            return STR_TYPE
        if t.value in ("void", "None"):
            return VOID_TYPE
        if t.value in ("list", "Array"):
            self.ts.expect("OP", "<")
            el = self._parse_type_ann()
            self.ts.expect("OP", ">")
            return ListType(el)
        if t.value in ("map", "Map"):
            self.ts.expect("OP", "<")
            k = self._parse_type_ann()
            self.ts.expect("PUNCT", ",")
            v = self._parse_type_ann()
            self.ts.expect("OP", ">")
            return MapType(k, v)
        if t.value in self.struct_fields:
            return StructType(t.value)
        raise UnsupportedFeatureError(f"Unsupported JS type annotation '{t.value}'", t.span)

    def _parse_class(self) -> StructDef:
        sp = self.ts.expect("IDENT", "class").span
        name = self.ts.expect("IDENT").value
        if self.ts.match("IDENT", "extends"):
            raise UnsupportedFeatureError("Class inheritance is not supported", sp)
        self.ts.expect("PUNCT", "{")
        fields: list[Param] = []
        field_types: dict[str, IRType] = {}
        while not self.ts.at("PUNCT", "}"):
            if self.ts.at("IDENT", "constructor"):
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                params: list[tuple[str, IRType]] = []
                while not self.ts.at("PUNCT", ")"):
                    pname = self.ts.expect("IDENT").value
                    pty: IRType = _PlaceholderType(f"{name}.{pname}")
                    if self.ts.match("PUNCT", ":"):
                        pty = self._parse_type_ann()
                    params.append((pname, pty))
                    if not self.ts.match("PUNCT", ","):
                        break
                self.ts.expect("PUNCT", ")")
                self.ts.expect("PUNCT", "{")
                while not self.ts.at("PUNCT", "}"):
                    self.ts.expect("IDENT", "this")
                    self.ts.expect("PUNCT", ".")
                    fname = self.ts.expect("IDENT").value
                    self.ts.expect("OP", "=")
                    rhs = self.ts.expect("IDENT").value
                    self.ts.match("PUNCT", ";")
                    match_ty = next((t for pn, t in params if pn == rhs), _PlaceholderType(f"{name}.{fname}"))
                    fields.append(Param(fname, match_ty, span=sp))
                    field_types[fname] = match_ty
                self.ts.expect("PUNCT", "}")
            else:
                raise UnsupportedFeatureError(
                    f"Only constructor field assignments supported in class '{name}'", self.ts.peek().span
                )
        self.ts.expect("PUNCT", "}")
        self.struct_fields[name] = [f.name for f in fields]
        self.struct_field_types[name] = field_types
        return StructDef(name, fields, span=sp)

    def _parse_function(self) -> FuncDef | None:
        sp = self.ts.expect("IDENT", "function").span
        name = self.ts.expect("IDENT").value
        self.ts.expect("PUNCT", "(")
        params: list[Param] = []
        while not self.ts.at("PUNCT", ")"):
            pname = self.ts.expect("IDENT").value
            pty: IRType = _PlaceholderType(f"{name}.{pname}")
            if self.ts.match("PUNCT", ":"):
                pty = self._parse_type_ann()
            params.append(Param(pname, pty, ParamMode.IN, span=sp))
            if not self.ts.match("PUNCT", ","):
                break
        self.ts.expect("PUNCT", ")")
        ret_ty: IRType = _PlaceholderType(f"{name}.__ret")
        if self.ts.match("PUNCT", ":"):
            ret_ty = self._parse_type_ann()
        if name in _RUNTIME_HELPERS:
            self._skip_block()
            return None
        body = self._parse_block()
        return FuncDef(name, params, ret_ty, body, span=sp)

    def _skip_block(self) -> None:
        self.ts.expect("PUNCT", "{")
        depth = 1
        while depth > 0 and not self.ts.at("EOF"):
            t = self.ts.advance()
            if t.kind == "PUNCT" and t.value == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.value == "}":
                depth -= 1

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

    def _parse_stmt(self) -> Stmt | None:
        tok = self.ts.peek()
        sp = tok.span
        if tok.kind == "IDENT":
            kw = tok.value
            if kw in _UNSUPPORTED_JS_KEYWORDS:
                raise UnsupportedFeatureError(f"Unsupported JS feature '{kw}'", sp)
            if kw in ("let", "const", "var"):
                if kw == "var":
                    raise UnsupportedFeatureError("Use 'let' or 'const' instead of 'var'", sp)
                self.ts.advance()
                name = self.ts.expect("IDENT").value
                ann: IRType | None = None
                if self.ts.match("PUNCT", ":"):
                    ann = self._parse_type_ann()
                self.ts.expect("OP", "=")
                init = self._parse_expr()
                self.ts.match("PUNCT", ";")
                return VarDecl(name, ann, init, span=sp)
            if kw == "if":
                return self._parse_if()
            if kw == "while":
                self.ts.advance()
                self.ts.expect("PUNCT", "(")
                cond = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                body = self._parse_block()
                return WhileStmt(cond, body, span=sp)
            if kw == "for":
                return self._parse_for()
            if kw == "break":
                self.ts.advance()
                self.ts.match("PUNCT", ";")
                return BreakStmt(span=sp)
            if kw == "continue":
                self.ts.advance()
                self.ts.match("PUNCT", ";")
                return ContinueStmt(span=sp)
            if kw == "return":
                self.ts.advance()
                if self.ts.at("PUNCT", ";") or self.ts.at("PUNCT", "}"):
                    self.ts.match("PUNCT", ";")
                    return ReturnStmt(None, span=sp)
                val = self._parse_expr()
                self.ts.match("PUNCT", ";")
                return ReturnStmt(val, span=sp)

        # Expression or assignment
        expr = self._parse_expr()
        # Check assignment operators
        if self.ts.at("OP", "="):
            self.ts.advance()
            rhs = self._parse_expr()
            self.ts.match("PUNCT", ";")
            return AssignStmt(self._expr_to_lvalue(expr), rhs, span=sp)
        for aug, bop in (("+=", BinOpKind.ADD), ("-=", BinOpKind.SUB), ("*=", BinOpKind.MUL), ("%=", BinOpKind.MOD)):
            if self.ts.at("OP", aug):
                self.ts.advance()
                rhs = self._parse_expr()
                self.ts.match("PUNCT", ";")
                return AugAssignStmt(self._expr_to_lvalue(expr), bop, rhs, span=sp)
        if self.ts.at("OP", "/="):
            raise UnsupportedFeatureError("'/=' is ambiguous in JS; use x = Math.trunc(x / y) or x = x / y", sp)
        if self.ts.match("OP", "++"):
            self.ts.match("PUNCT", ";")
            return AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.ADD, IntLit(1, span=sp), span=sp)
        if self.ts.match("OP", "--"):
            self.ts.match("PUNCT", ";")
            return AugAssignStmt(self._expr_to_lvalue(expr), BinOpKind.SUB, IntLit(1, span=sp), span=sp)

        self.ts.match("PUNCT", ";")

        # Lower console.log(...) -> PrintStmt
        if isinstance(expr, _ConsoleLogExpr):
            unwrapped = [
                a.args[0] if isinstance(a, BuiltinExpr) and a.op == BuiltinKind.TO_STR else a
                for a in expr.args
            ]
            return PrintStmt(unwrapped, span=sp)
        # Lower `m.set(k, v)` -> AssignStmt(IndexLValue(m, k), v)
        if isinstance(expr, _MapSetExpr):
            return AssignStmt(IndexLValue(self._expr_to_lvalue(expr.obj), expr.key, span=sp), expr.val, span=sp)
        return ExprStmt(expr, span=sp)

    def _expr_to_lvalue(self, expr: Expr) -> LValue:
        if isinstance(expr, VarExpr):
            return VarLValue(expr.name, span=expr.span)
        if isinstance(expr, FieldAccess):
            return FieldLValue(self._expr_to_lvalue(expr.obj), expr.field_name, span=expr.span)
        if isinstance(expr, IndexAccess):
            return IndexLValue(self._expr_to_lvalue(expr.obj), expr.index, span=expr.span)
        if isinstance(expr, _MapGetExpr):
            return IndexLValue(self._expr_to_lvalue(expr.obj), expr.key, span=expr.span)
        raise ParseError("Invalid assignment target", expr.span)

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
        # for (const x of iter)
        if self.ts.at("IDENT") and self.ts.peek().value in ("const", "let") and self.ts.peek(1).kind == "IDENT" and self.ts.peek(2).value == "of":
            self.ts.advance()
            var = self.ts.expect("IDENT").value
            self.ts.expect("IDENT", "of")
            it = self._parse_expr()
            self.ts.expect("PUNCT", ")")
            body = self._parse_block()
            # Unwrap `for (const k of _pgSortedKeys(m))` -> `for (k, v) in m` if first stmt is `const v = m.get(k);`
            if isinstance(it, BuiltinExpr) and it.op == BuiltinKind.MAP_KEYS:
                map_expr = it.args[0]
                if (
                    body
                    and isinstance(body[0], VarDecl)
                    and isinstance(body[0].init, _MapGetExpr)
                    and isinstance(body[0].init.key, VarExpr)
                    and body[0].init.key.name == var
                ):
                    val_name = body[0].name
                    return ForEachStmt(val_name, var, map_expr, body[1:], span=sp)
                return ForEachStmt(var, None, map_expr, body, span=sp)
            return ForEachStmt(var, None, it, body, span=sp)

        # C-style for (let i = start, [__step = S]; cond; update)
        if self.ts.at("IDENT") and self.ts.peek().value in ("let", "const"):
            self.ts.advance()
        var = self.ts.expect("IDENT").value
        self.ts.expect("OP", "=")
        start = self._parse_expr()
        step_expr: Expr | None = None
        if self.ts.match("PUNCT", ","):
            # `let i = s, __step = step_expr;` emitted by JSBackend
            self.ts.expect("IDENT", "__step")
            self.ts.expect("OP", "=")
            step_expr = self._parse_expr()
        self.ts.expect("PUNCT", ";")

        # Parse condition: either `i < end`, `i <= end`, or `__step >= 0 ? i < end : i > end`
        if step_expr is not None and self.ts.at("IDENT", "__step"):
            # Skip ternary condition produced by JSBackend
            while not self.ts.at("OP", "<") and not self.ts.at("OP", "<="):
                self.ts.advance()
            inclusive = self.ts.advance().value == "<="
            end = self._parse_expr()
            # Skip `: i > end`
            while not self.ts.at("PUNCT", ";"):
                self.ts.advance()
        else:
            self.ts.expect("IDENT", var)
            cmp_tok = self.ts.expect("OP")
            if cmp_tok.value not in ("<", "<="):
                raise UnsupportedFeatureError("for-range loop must use '<' or '<=' bound", cmp_tok.span)
            inclusive = cmp_tok.value == "<="
            end = self._parse_expr()
        self.ts.expect("PUNCT", ";")

        # Update: `i++` or `i += step`
        self.ts.expect("IDENT", var)
        if self.ts.match("OP", "++"):
            pass
        elif self.ts.match("OP", "+="):
            if step_expr is None:
                step_expr = self._parse_expr()
            else:
                self.ts.expect("IDENT", "__step")
        else:
            raise UnsupportedFeatureError("for-range update must be 'i++' or 'i += step'", self.ts.peek().span)
        self.ts.expect("PUNCT", ")")
        body = self._parse_block()
        return ForRangeStmt(var, start, end, inclusive, step_expr, body, span=sp)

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
        while self.ts.at("OP") and self.ts.peek().value in ("===", "==", "!==", "!="):
            op_tok = self.ts.advance()
            right = self._parse_rel()
            kind = BinOpKind.EQ if op_tok.value in ("===", "==") else BinOpKind.NE
            left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_rel(self) -> Expr:
        left = self._parse_add()
        while self.ts.at("OP") and self.ts.peek().value in ("<", "<=", ">", ">="):
            op_tok = self.ts.advance()
            right = self._parse_add()
            kind = {
                "<": BinOpKind.LT,
                "<=": BinOpKind.LE,
                ">": BinOpKind.GT,
                ">=": BinOpKind.GE,
            }[op_tok.value]
            left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.ts.at("OP") and self.ts.peek().value in ("+", "-"):
            op_tok = self.ts.advance()
            right = self._parse_mul()
            kind = BinOpKind.ADD if op_tok.value == "+" else BinOpKind.SUB
            left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self.ts.at("OP") and self.ts.peek().value in ("*", "/", "%"):
            op_tok = self.ts.advance()
            right = self._parse_unary()
            kind = {"*": BinOpKind.MUL, "/": BinOpKind.FDIV, "%": BinOpKind.MOD}[op_tok.value]
            left = BinOp(kind, left, right, span=op_tok.span)
        return left

    def _parse_unary(self) -> Expr:
        if self.ts.at("OP", "-"):
            sp = self.ts.advance().span
            operand = self._parse_unary()
            if isinstance(operand, IntLit):
                return IntLit(-operand.value, span=sp)
            if isinstance(operand, FloatLit):
                return FloatLit(-operand.value, span=sp)
            return UnaryOp(UnaryOpKind.NEG, operand, span=sp)
        if self.ts.at("OP", "!"):
            sp = self.ts.advance().span
            return UnaryOp(UnaryOpKind.NOT, self._parse_unary(), span=sp)
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self.ts.match("PUNCT", "."):
                member = self.ts.expect("IDENT")
                if self.ts.match("PUNCT", "("):
                    args = self._parse_arg_list()
                    expr = self._lower_method_call(expr, member.value, args, member.span)
                else:
                    if member.value == "length":
                        expr = PendingLen(expr, member.span)
                    elif member.value == "size":
                        expr = BuiltinExpr(BuiltinKind.MAP_LEN, [expr], span=member.span)
                    else:
                        expr = FieldAccess(expr, member.value, span=member.span)
            elif self.ts.match("PUNCT", "["):
                idx = self._parse_expr()
                self.ts.expect("PUNCT", "]")
                expr = IndexAccess(expr, idx, span=expr.span)
            else:
                break
        return expr

    def _lower_method_call(self, obj: Expr, method: str, args: list[Expr], sp: SourceSpan) -> Expr:
        if isinstance(obj, VarExpr):
            if obj.name == "console" and method == "log":
                return _ConsoleLogExpr(args, sp)
            if obj.name == "Math":
                if method == "trunc" and len(args) == 1:
                    inner = args[0]
                    if isinstance(inner, BinOp) and inner.op == BinOpKind.FDIV:
                        return BinOp(BinOpKind.IDIV, inner.left, inner.right, span=sp)
                    return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)
                if method == "abs" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.ABS, args, span=sp)
                if method == "min" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
                if method == "max" and len(args) == 2:
                    return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
                if method == "sqrt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.SQRT, args, span=sp)
                if method == "floor" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.FLOOR, args, span=sp)
                if method == "ceil" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.CEIL, args, span=sp)
                raise UnsupportedFeatureError(f"Unsupported Math.{method}()", sp)

        if method == "push" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.LIST_PUSH, [obj, args[0]], span=sp)
        if method == "pop" and len(args) == 0:
            return BuiltinExpr(BuiltinKind.LIST_POP, [obj], span=sp)
        if method == "includes" and len(args) == 1:
            return PendingContains(obj, args[0], span=sp)
        if method == "slice" and len(args) == 2:
            # Handle `.slice(a, b).map(_pgClone)` or plain `.slice(a, b)`
            return PendingSlice(obj, args[0], args[1], span=sp)
        if method == "map" and len(args) == 1 and isinstance(args[0], VarExpr) and args[0].name == "_pgClone":
            return obj
        if method == "some" and len(args) == 1 and isinstance(args[0], _ArrowEqExpr):
            return BuiltinExpr(BuiltinKind.LIST_CONTAINS, [obj, args[0].rhs], span=sp)
        if method == "has" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_HAS, [obj, args[0]], span=sp)
        if method == "get" and len(args) == 1:
            return _MapGetExpr(obj, args[0], sp)
        if method == "set" and len(args) == 2:
            return _MapSetExpr(obj, args[0], args[1], sp)
        if method == "delete" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_REMOVE, [obj, args[0]], span=sp)
        if method == "toUpperCase" and len(args) == 0:
            return BuiltinExpr(BuiltinKind.STR_UPPER, [obj], span=sp)
        if method == "toLowerCase" and len(args) == 0:
            return BuiltinExpr(BuiltinKind.STR_LOWER, [obj], span=sp)
        if method == "trim" and len(args) == 0:
            return BuiltinExpr(BuiltinKind.STR_TRIM, [obj], span=sp)
        if method == "split" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_SPLIT, [obj, args[0]], span=sp)
        if method == "join" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_JOIN, [obj, args[0]], span=sp)
        if method == "replaceAll" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_REPLACE, [obj, args[0], args[1]], span=sp)
        if method == "charAt" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_CHAR_AT, [obj, args[0]], span=sp)
        raise UnsupportedFeatureError(f"Unsupported JS method '.{method}()'", sp)

    def _parse_arg_list(self) -> list[Expr]:
        args: list[Expr] = []
        while not self.ts.at("PUNCT", ")"):
            # Recognize arrow callback `__x => _pgEq(__x, rhs)` emitted by JSBackend
            if self.ts.at("IDENT") and self.ts.peek(1).value == "=>":
                self.ts.advance()
                self.ts.advance()
                body_e = self._parse_expr()
                if isinstance(body_e, BinOp) and body_e.op == BinOpKind.EQ:
                    args.append(_ArrowEqExpr(body_e.right, body_e.span))
                else:
                    raise UnsupportedFeatureError("Arrow functions are not supported", self.ts.peek().span)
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
            if tok.value == "new":
                self.ts.advance()
                cname = self.ts.expect("IDENT")
                self.ts.expect("PUNCT", "(")
                args = self._parse_arg_list()
                if cname.value == "Map":
                    if not args:
                        return MapLit([], span=sp)
                    if len(args) == 1 and isinstance(args[0], ListLit):
                        entries: list[tuple[Expr, Expr]] = []
                        for item in args[0].elems:
                            if not isinstance(item, ListLit) or len(item.elems) != 2:
                                raise ParseError("new Map([[k, v], ...]) expects 2-element arrays", sp)
                            entries.append((item.elems[0], item.elems[1]))
                        return MapLit(entries, span=sp)
                    raise ParseError("Invalid new Map(...) constructor", sp)
                if cname.value not in self.struct_fields:
                    raise UnsupportedFeatureError(f"Unknown class '{cname.value}'", cname.span)
                fnames = self.struct_fields[cname.value]
                if len(args) != len(fnames):
                    raise ParseError(f"'{cname.value}' expects {len(fnames)} args, got {len(args)}", sp)
                return StructLit(cname.value, list(zip(fnames, args)), span=sp)

            ident = self.ts.advance().value
            if self.ts.match("PUNCT", "("):
                if ident in ("eval", "Function", "setTimeout", "setInterval"):
                    raise UnsupportedFeatureError(f"Dynamic JS feature '{ident}()' is not supported", sp)
                args = self._parse_arg_list()
                if ident == "_pgClone" and len(args) == 1:
                    return args[0]
                if ident == "_pgEq" and len(args) == 2:
                    return BinOp(BinOpKind.EQ, args[0], args[1], span=sp)
                if ident == "_pgSortedKeys" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.MAP_KEYS, args, span=sp)
                if ident == "_pgFloorDiv" and len(args) == 2:
                    return BinOp(BinOpKind.FLOOR_DIV, args[0], args[1], span=sp)
                if ident == "_pgToInt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)
                if ident == "_pgFmt" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)
                if ident == "Number" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_FLOAT, args, span=sp)
                if ident == "parseInt" and len(args) >= 1:
                    return BuiltinExpr(BuiltinKind.TO_INT, [args[0]], span=sp)
                if ident == "String" and len(args) == 1:
                    return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)
                return CallExpr(ident, args, span=sp)
            return VarExpr(ident, span=sp)

        if self.ts.match("PUNCT", "["):
            elems: list[Expr] = []
            while not self.ts.at("PUNCT", "]"):
                elems.append(self._parse_expr())
                if not self.ts.match("PUNCT", ","):
                    break
            self.ts.expect("PUNCT", "]")
            return ListLit(elems, span=sp)

        if self.ts.match("PUNCT", "{"):
            entries = []
            while not self.ts.at("PUNCT", "}"):
                if self.ts.at("STR"):
                    k_expr: Expr = StrLit(self.ts.advance().value, span=sp)
                elif self.ts.at("IDENT"):
                    k_expr = StrLit(self.ts.advance().value, span=sp)
                else:
                    raise UnsupportedFeatureError("Object literal keys must be strings or identifiers", self.ts.peek().span)
                self.ts.expect("PUNCT", ":")
                v_expr = self._parse_expr()
                entries.append((k_expr, v_expr))
                if not self.ts.match("PUNCT", ","):
                    break
            self.ts.expect("PUNCT", "}")
            return MapLit(entries, span=sp)

        if self.ts.match("PUNCT", "("):
            inner = self._parse_expr()
            # Recognize `_pgClone(m.get(k))` / ternary `m.has(k) ? _pgClone(m.get(k)) : def` emitted by JSBackend for MAP_GET_OR
            if self.ts.match("PUNCT", "?"):
                then_e = self._parse_expr()
                self.ts.expect("PUNCT", ":")
                else_e = self._parse_expr()
                self.ts.expect("PUNCT", ")")
                if isinstance(inner, BuiltinExpr) and inner.op == BuiltinKind.MAP_HAS:
                    return BuiltinExpr(BuiltinKind.MAP_GET_OR, [inner.args[0], inner.args[1], else_e], span=sp)
                raise UnsupportedFeatureError("Ternary '?:' expressions are not supported", sp)
            self.ts.expect("PUNCT", ")")
            return inner

        raise ParseError(f"Unexpected token {tok.kind}({tok.value!r})", sp)

    def _infer_js_types(self, prog: Program) -> Program:
        """Infer untyped JS struct fields, function param types, and return types."""
        # Lower _MapGetExpr -> IndexAccess first
        def lower_expr(e: Expr) -> Expr:
            if isinstance(e, _MapGetExpr):
                return IndexAccess(lower_expr(e.obj), lower_expr(e.key), span=e.span)
            if isinstance(e, ListLit):
                e.elems = [lower_expr(x) for x in e.elems]
            elif isinstance(e, MapLit):
                e.entries = [(lower_expr(k), lower_expr(v)) for k, v in e.entries]
            elif isinstance(e, StructLit):
                e.fields = [(k, lower_expr(v)) for k, v in e.fields]
            elif isinstance(e, FieldAccess):
                e.obj = lower_expr(e.obj)
            elif isinstance(e, IndexAccess):
                e.obj = lower_expr(e.obj)
                e.index = lower_expr(e.index)
            elif isinstance(e, UnaryOp):
                e.operand = lower_expr(e.operand)
            elif isinstance(e, BinOp):
                e.left = lower_expr(e.left)
                e.right = lower_expr(e.right)
            elif isinstance(e, CallExpr):
                e.args = [lower_expr(a) for a in e.args]
            elif isinstance(e, BuiltinExpr):
                e.args = [lower_expr(a) for a in e.args]
            return e

        def lower_stmts(stmts: list[Stmt]) -> None:
            for st in stmts:
                if isinstance(st, VarDecl):
                    st.init = lower_expr(st.init)
                elif isinstance(st, (AssignStmt, AugAssignStmt)):
                    st.value = lower_expr(st.value)
                elif isinstance(st, IfStmt):
                    st.cond = lower_expr(st.cond)
                    lower_stmts(st.then_body)
                    lower_stmts(st.else_body)
                elif isinstance(st, WhileStmt):
                    st.cond = lower_expr(st.cond)
                    lower_stmts(st.body)
                elif isinstance(st, ForRangeStmt):
                    st.start = lower_expr(st.start)
                    st.end = lower_expr(st.end)
                    if st.step:
                        st.step = lower_expr(st.step)
                    lower_stmts(st.body)
                elif isinstance(st, ForEachStmt):
                    st.iterable = lower_expr(st.iterable)
                    lower_stmts(st.body)
                elif isinstance(st, ReturnStmt) and st.value:
                    st.value = lower_expr(st.value)
                elif isinstance(st, ExprStmt):
                    st.expr = lower_expr(st.expr)
                elif isinstance(st, PrintStmt):
                    st.args = [lower_expr(a) for a in st.args]

        for fn in prog.functions:
            lower_stmts(fn.body)

        # Iterative type propagation
        funcs_by_name = {f.name: f for f in prog.functions}
        structs_by_name = {s.name: s for s in prog.structs}

        def is_concrete(t: IRType | None) -> bool:
            return t is not None and not isinstance(t, _PlaceholderType)

        def infer_e(e: Expr, env: dict[str, IRType], expected: IRType | None = None) -> IRType | None:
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
                sdef = structs_by_name.get(e.struct_name)
                if sdef:
                    for idx, ((fname, fval), fparam) in enumerate(zip(e.fields, sdef.fields)):
                        ft = infer_e(fval, env, fparam.ty if is_concrete(fparam.ty) else None)
                        if not is_concrete(fparam.ty) and is_concrete(ft):
                            sdef.fields[idx] = Param(fparam.name, ft, span=fparam.span)  # type: ignore[arg-type]
                return StructType(e.struct_name)
            if isinstance(e, ListLit):
                exp_el = expected.elem if isinstance(expected, ListType) else None
                if e.elems:
                    et = infer_e(e.elems[0], env, exp_el)
                    return ListType(et) if is_concrete(et) else None
                return ListType(exp_el) if is_concrete(exp_el) else None
            if isinstance(e, MapLit):
                exp_k = expected.key if isinstance(expected, MapType) else None
                exp_v = expected.val if isinstance(expected, MapType) else None
                if e.entries:
                    kt = infer_e(e.entries[0][0], env, exp_k)
                    vt = infer_e(e.entries[0][1], env, exp_v)
                    return MapType(kt, vt) if is_concrete(kt) and is_concrete(vt) else None
                return MapType(exp_k, exp_v) if is_concrete(exp_k) and is_concrete(exp_v) else None
            if isinstance(e, FieldAccess):
                ot = infer_e(e.obj, env)
                if isinstance(ot, StructType) and ot.name in structs_by_name:
                    for f in structs_by_name[ot.name].fields:
                        if f.name == e.field_name and is_concrete(f.ty):
                            return f.ty
            if isinstance(e, IndexAccess):
                ot = infer_e(e.obj, env)
                if isinstance(ot, ListType):
                    return ot.elem
                if isinstance(ot, MapType):
                    return ot.val
            if isinstance(e, UnaryOp):
                return BOOL_TYPE if e.op == UnaryOpKind.NOT else infer_e(e.operand, env, expected)
            if isinstance(e, BinOp):
                lt = infer_e(e.left, env)
                rt = infer_e(e.right, env)
                if e.op in (BinOpKind.EQ, BinOpKind.NE, BinOpKind.LT, BinOpKind.LE, BinOpKind.GT, BinOpKind.GE, BinOpKind.AND, BinOpKind.OR):
                    return BOOL_TYPE
                if e.op == BinOpKind.FDIV:
                    return FLOAT_TYPE
                if e.op in (BinOpKind.IDIV, BinOpKind.FLOOR_DIV, BinOpKind.MOD):
                    return INT_TYPE
                if lt == STR_TYPE or rt == STR_TYPE:
                    return STR_TYPE
                if lt == FLOAT_TYPE or rt == FLOAT_TYPE:
                    return FLOAT_TYPE
                return lt or rt
            if isinstance(e, CallExpr) and e.func in funcs_by_name:
                callee = funcs_by_name[e.func]
                for idx, (p, arg) in enumerate(zip(callee.params, e.args)):
                    at = infer_e(arg, env, p.ty if is_concrete(p.ty) else None)
                    if not is_concrete(p.ty) and is_concrete(at):
                        callee.params[idx] = Param(p.name, at, p.mode, span=p.span)  # type: ignore[arg-type]
                    elif is_concrete(p.ty) and isinstance(arg, VarExpr) and arg.name not in env:
                        env[arg.name] = p.ty
                if is_concrete(callee.return_type):
                    return callee.return_type
                return None
            if isinstance(e, BuiltinExpr):
                for a in e.args:
                    infer_e(a, env)
                if e.op == BuiltinKind.LIST_PUSH and isinstance(e.args[0], VarExpr):
                    vt = infer_e(e.args[1], env)
                    if is_concrete(vt) and e.args[0].name not in env:
                        env[e.args[0].name] = ListType(vt)  # type: ignore[arg-type]
                if e.op in (BuiltinKind.STR_UPPER, BuiltinKind.STR_LOWER, BuiltinKind.STR_TRIM, BuiltinKind.STR_JOIN, BuiltinKind.STR_REPLACE, BuiltinKind.STR_SUBSTR, BuiltinKind.STR_CHAR_AT, BuiltinKind.TO_STR):
                    return STR_TYPE
                if e.op == BuiltinKind.STR_SPLIT:
                    return ListType(STR_TYPE)
                if e.op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN, BuiltinKind.FLOOR, BuiltinKind.CEIL, BuiltinKind.TO_INT):
                    return INT_TYPE
                if e.op in (BuiltinKind.SQRT, BuiltinKind.TO_FLOAT):
                    return FLOAT_TYPE
                if e.op in (BuiltinKind.LIST_CONTAINS, BuiltinKind.STR_CONTAINS, BuiltinKind.MAP_HAS):
                    return BOOL_TYPE
                if e.op in (BuiltinKind.ABS, BuiltinKind.MIN, BuiltinKind.MAX):
                    return infer_e(e.args[0], env)
                if e.op == BuiltinKind.LIST_POP:
                    lt = infer_e(e.args[0], env)
                    if isinstance(lt, ListType):
                        return lt.elem
                if e.op == BuiltinKind.MAP_KEYS:
                    mt = infer_e(e.args[0], env)
                    if isinstance(mt, MapType):
                        return ListType(mt.key)
                if e.op == BuiltinKind.MAP_GET_OR:
                    mt = infer_e(e.args[0], env)
                    if isinstance(mt, MapType):
                        return mt.val
                    return infer_e(e.args[2], env)
            return None

        def infer_stmts(fn: FuncDef, stmts: list[Stmt], env: dict[str, IRType]) -> bool:
            has_val_ret = False
            for st in stmts:
                if isinstance(st, VarDecl):
                    t = infer_e(st.init, env, st.ty)
                    if st.ty is None and is_concrete(t):
                        st.ty = t
                    if is_concrete(st.ty):
                        env[st.name] = st.ty  # type: ignore[assignment]
                elif isinstance(st, AssignStmt):
                    vt = infer_e(st.value, env)
                    if isinstance(st.target, IndexLValue) and isinstance(st.target.target, VarLValue):
                        cname = st.target.target.name
                        kt = infer_e(st.target.index, env)
                        if cname not in env and is_concrete(kt) and is_concrete(vt):
                            if kt == STR_TYPE or (isinstance(kt, PrimType) and kt != INT_TYPE):
                                env[cname] = MapType(kt, vt)  # type: ignore[arg-type]
                            else:
                                # Could be ListType or MapType[int, V]; disambiguate via MapLit init if present
                                env[cname] = MapType(kt, vt) if any(
                                    isinstance(vd, VarDecl) and vd.name == cname and isinstance(vd.init, MapLit)
                                    for vd in fn.body
                                ) else ListType(vt)  # type: ignore[arg-type]
                    elif isinstance(st.target, IndexLValue):
                        infer_e(st.target.index, env)
                elif isinstance(st, AugAssignStmt):
                    infer_e(st.value, env)
                elif isinstance(st, IfStmt):
                    infer_e(st.cond, env, BOOL_TYPE)
                    t_env = dict(env)
                    e_env = dict(env)
                    has_val_ret |= infer_stmts(fn, st.then_body, t_env)
                    has_val_ret |= infer_stmts(fn, st.else_body, e_env)
                    for k, v in {**t_env, **e_env}.items():
                        if k not in env and is_concrete(v):
                            env[k] = v
                elif isinstance(st, WhileStmt):
                    infer_e(st.cond, env, BOOL_TYPE)
                    w_env = dict(env)
                    has_val_ret |= infer_stmts(fn, st.body, w_env)
                    for k, v in w_env.items():
                        if k not in env and is_concrete(v):
                            env[k] = v
                elif isinstance(st, ForRangeStmt):
                    infer_e(st.start, env, INT_TYPE)
                    infer_e(st.end, env, INT_TYPE)
                    if st.step:
                        infer_e(st.step, env, INT_TYPE)
                    sub = dict(env)
                    sub[st.var] = INT_TYPE
                    has_val_ret |= infer_stmts(fn, st.body, sub)
                    for k, v in sub.items():
                        if k != st.var and k not in env and is_concrete(v):
                            env[k] = v
                elif isinstance(st, ForEachStmt):
                    ity = infer_e(st.iterable, env)
                    sub = dict(env)
                    if isinstance(ity, ListType):
                        sub[st.var] = ity.elem
                    elif isinstance(ity, MapType):
                        if st.key_var:
                            sub[st.key_var] = ity.key
                            sub[st.var] = ity.val
                        else:
                            sub[st.var] = ity.key
                    has_val_ret |= infer_stmts(fn, st.body, sub)
                    for k, v in sub.items():
                        if k not in (st.var, st.key_var) and k not in env and is_concrete(v):
                            env[k] = v
                elif isinstance(st, ReturnStmt):
                    if st.value is not None:
                        has_val_ret = True
                        rt = infer_e(st.value, env, fn.return_type if is_concrete(fn.return_type) else None)
                        if not is_concrete(fn.return_type) and is_concrete(rt):
                            fn.return_type = rt  # type: ignore[assignment]
                elif isinstance(st, ExprStmt):
                    infer_e(st.expr, env)
                elif isinstance(st, PrintStmt):
                    for a in st.args:
                        infer_e(a, env)
            return has_val_ret

        for _ in range(len(prog.functions) + 4):
            for fn in prog.functions:
                env = {p.name: p.ty for p in fn.params if is_concrete(p.ty)}
                has_val_ret = infer_stmts(fn, fn.body, env)
                for idx, p in enumerate(fn.params):
                    if not is_concrete(p.ty) and p.name in env and is_concrete(env[p.name]):
                        fn.params[idx] = Param(p.name, env[p.name], p.mode, span=p.span)
                for st in fn.body:
                    if isinstance(st, VarDecl) and st.ty is None and st.name in env and is_concrete(env[st.name]):
                        st.ty = env[st.name]
                if isinstance(fn.return_type, _PlaceholderType) and not has_val_ret:
                    fn.return_type = VOID_TYPE

        # Ensure no unresolved placeholder types remain
        for s in prog.structs:
            for f in s.fields:
                if isinstance(f.ty, _PlaceholderType):
                    raise TypeCheckError(f"Could not infer type of JS class field '{s.name}.{f.name}'", s.span)
        for fn in prog.functions:
            for p in fn.params:
                if isinstance(p.ty, _PlaceholderType):
                    raise TypeCheckError(f"Could not infer type of JS parameter '{p.name}' in '{fn.name}'", fn.span)
            if isinstance(fn.return_type, _PlaceholderType):
                raise TypeCheckError(f"Could not infer return type of JS function '{fn.name}'", fn.span)

        return prog


class _ConsoleLogExpr(Expr):
    def __init__(self, args: list[Expr], span: SourceSpan) -> None:
        super().__init__(span=span)
        self.args = args


class _MapGetExpr(Expr):
    def __init__(self, obj: Expr, key: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key


class _MapSetExpr(Expr):
    def __init__(self, obj: Expr, key: Expr, val: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.obj = obj
        self.key = key
        self.val = val


class _ArrowEqExpr(Expr):
    def __init__(self, rhs: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.rhs = rhs


def parse_js(source: str, filename: str = "<js>") -> Program:
    return JSFrontend(source, filename).parse()
